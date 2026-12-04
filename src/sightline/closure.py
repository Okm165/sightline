"""Global consistency from revisits: loop closure within a segment, registration across segments.

The map's global shape is not observable from reprojection - a trajectory that bends takes
the landmarks it triangulated with it.  A revisit (two keyframes seeing one place at
different times, verified from the images alone) is the independent measurement.  Within a
segment the Sim(3) pose graph closes every verified revisit; across segments the revisits
register whole segments onto each other.  Both rewrite the trajectory and the landmark store
together, and nothing else: these are functions of those two.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from . import loop, posegraph
from .camera import Camera
from .frames import Config
from .keyframes import KeypointCache, keypoint_points, triangulation_baseline
from .landmarks import LandmarkStore
from .rigid import Rigid, rotation_angle_deg
from .trajectory import Trajectory

FloatArray = npt.NDArray[np.float64]
IdArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]


def covisible(segments: IdArray, track_ids: list[IdArray]) -> BoolArray:
    """``(n, n)``: keyframes of one segment that observe a common track (covisibility).

    ORB-SLAM's covisibility graph: an edge wherever two keyframes share an observation.
    Ids are taken per segment - an id seen again in a later segment joins nothing.  The
    diagonal is True.
    """
    count = segments.size
    owner = np.concatenate(
        [np.full(ids.size, k, np.int64) for k, ids in enumerate(track_ids)]
        or [np.zeros(0, np.int64)]
    )
    ids = np.concatenate(track_ids or [np.zeros(0, np.int64)])
    # One integer per (segment, id); ids are counted from zero.
    keys, column = np.unique(segments[owner] * (ids.max(initial=0) + 1) + ids, return_inverse=True)
    incidence = csr_matrix((np.ones(owner.size), (owner, column)), shape=(count, keys.size))
    shared = np.asarray((incidence @ incidence.T).toarray() > 0.0, np.bool_)
    shared[np.arange(count), np.arange(count)] = True
    return shared


def apply_regauges(trajectory: Trajectory, store: LandmarkStore) -> int:
    """Label the keyframes placed by a relocalisation into another segment with that segment.

    A relocalised pose is measured against the map of the keyframe it was placed on.  When that
    keyframe belongs to another segment, the estimate has moved into that segment's frame and unit -
    and stays there until the next bridge - while the frames keep the label they had.  A label is
    the gauge the global stage moves a keyframe with, so left as it is the stretch is transformed by
    the wrong segment's registration, and the pose graph reads the jump between the two frames as an
    odometry step.  On a test recording a relocalisation placed the camera against a keyframe of
    another segment, 9.4 map units away in 21 frames; the 80 frames after it ended 2.8x off in scale
    and 3 viewing depths from their place - the whole layout error of that part of the map (0.42 ->
    0.012 viewing depths, p90).

    For each recorded relocalisation (``Trajectory.regauged``): the keyframes from the first
    one placed after it to the end of its run take the target segment's label, as do the
    landmarks they were the first to observe, and the chain entry into the stretch is
    dropped (there is no odometry across the change of frame).  The online pass is not
    involved: it only records the event.  Returns the number of keyframes relabelled.
    """
    keyframes = trajectory.keyframes
    relabelled = 0
    for first, target in trajectory.regauged:
        if first >= len(keyframes) or keyframes[first].segment == target:
            continue
        left = keyframes[first].segment
        last = first
        while last < len(keyframes) and keyframes[last].segment == left:
            last += 1
        moved = np.array([kf.frame_id for kf in keyframes[first:last]], np.int64)
        frame_ids = {kf.frame_id for kf in keyframes}
        oid, _, _, _, frame = trajectory.observations(
            store.ids, [h for h in trajectory.history if h.frame_id in frame_ids]
        )
        if oid.size:
            order = np.lexsort((frame, oid))
            observed, at = np.unique(oid[order], return_index=True)
            born_here = observed[np.isin(frame[order][at], moved)]
            rows = store.rows(born_here)
            rows = rows[rows >= 0]
            store.segment[rows[store.segment[rows] == left]] = target
        for index in range(first, last):
            keyframes[index] = replace(keyframes[index], segment=target)
        trajectory.chain.pop(keyframes[first].frame_id, None)
        relabelled += last - first
    trajectory.regauged = ()
    return relabelled


def find_revisits(trajectory: Trajectory, camera: Camera, config: Config) -> list[loop.ImageLink]:
    """Image-verified links between keyframes that may be revisits of one another.

    A candidate is never covisible with its query (ORB-SLAM's rule: two keyframes that
    share a track are already held together by the adjustment), and candidates compete
    per covisible group, one place per slot (``loop.find_links``).  A fixed gap of 40
    keyframes stood in for this and excluded every revisit inside a test recording's long
    segment, which return 30-40 keyframes later; with the thumbnail shortlist filled by
    the keyframe itself and its neighbours, no seed survived the gap at all.
    """
    keyframes = trajectory.keyframes
    if len(keyframes) < 2:
        return []
    return loop.find_links(
        [(kf.frame_id, kf.segment, kf.features) for kf in keyframes],
        camera,
        config,
        covisible(
            np.array([kf.segment for kf in keyframes], np.int64), [kf.ids for kf in keyframes]
        ),
    )


def audit_revisits(
    trajectory: Trajectory,
    links: list[loop.ImageLink],
    camera: Camera,
    config: Config,
    diag: dict[str, float],
    *,
    prefix: str = "",
) -> None:
    """Measure the map against the revisits *within* a segment.

    Reprojection cannot detect a bend of the trajectory: the landmarks were
    triangulated from it, so a bent map reprojects onto its own images.  A revisit can:
    the points each visit reconstructs with its own neighbours are two local copies of
    one place, and the similarity that aligns them (:func:`loop_measurements`) is the
    relative pose of the two cameras measured without the path between them.  The map
    states its own; their disagreement in rotation and in scale is the drift accumulated
    between the visits.  Measurement only.

    The link's essential-matrix rotation is *not* that measurement.  Judged by COLMAP on
    a test recording it is off by more than 10 deg for 18 % of links (p90 16.5 deg; a small
    cluster of matches does not separate rotation from translation, and a refit on the
    inliers does not help), where the similarity is off by more than 10 deg for 3 % (p90
    6.6 deg) - an audit on the link rotations reported a 17 deg tail that loop closure
    "did not fix" while the map agreed with COLMAP to 2 deg.
    """
    keyframes = trajectory.keyframes
    frame_segment = {kf.frame_id: kf.segment for kf in keyframes}
    within = [link for link in links if frame_segment[link.a] == frame_segment[link.b]]
    rotation_error: list[float] = []
    scale_error: list[float] = []
    gaps: list[float] = []
    for ka, kb, similarity in loop_measurements(trajectory, within, camera, config, final=True):
        first, second = keyframes[ka].pose, keyframes[kb].pose
        rotation_error.append(rotation_angle_deg(similarity.rotation.T @ second.R @ first.R.T))
        scale_error.append(abs(float(np.log(similarity.scale))))
        gaps.append(float(abs(keyframes[kb].frame_id - keyframes[ka].frame_id)))
    diag[f"{prefix}revisit_links"] = float(len(rotation_error))
    if not rotation_error:
        return
    diag[f"{prefix}revisit_rotation_deg_p50"] = float(np.median(rotation_error))
    diag[f"{prefix}revisit_rotation_deg_p90"] = float(np.percentile(rotation_error, 90))
    diag[f"{prefix}revisit_log_scale_p50"] = float(np.median(scale_error))
    diag[f"{prefix}revisit_log_scale_p90"] = float(np.percentile(scale_error, 90))
    diag[f"{prefix}revisit_gap_frames_p50"] = float(np.median(gaps))
    diag[f"{prefix}revisit_gap_frames_max"] = float(np.max(gaps))


# Keyframe indices of a revisit and the similarity between the two cameras.
Loop = tuple[int, int, loop.LoopMeasurement]


def loop_measurements(
    trajectory: Trajectory,
    links: list[loop.ImageLink],
    camera: Camera,
    config: Config,
    cache: KeypointCache | None = None,
    *,
    final: bool = False,
) -> list[Loop]:
    """Similarity of every link whose verified matches both visits reconstructed.

        ``final`` is the one solve after the last frame: every determined point of the two
        keyframes takes part, weighed by its covariance (they are honest at every precision,
        and 3,111 of 4,159 links are measured instead of 1,905), the similarity is the
        unbiased one, and the link's scale carries what its points share (below).

        While the map is built the measurement is the one the online pass has always made:
        points of landmark precision, the fit linearised at the measured points (0.3-0.6 % low
        in scale with such points), no more claimed about the scale than the fit says.  There
        each batch of measurements is applied at once, to a map the tracker goes on using, and
        what is right for one solve was worse for a sequence of them, as measured on full runs
    : with every point 265 closures instead of 166, twice the scale change
        in each, and a surface at 66-69 % of the reference points instead of 78-81 %; with only
        the unbiased fit, three runs of three 0.5-2.0 points below the same global stage on the
        unchanged online pass.  Until the pose graph's chain is as honest as its links the
        online pass is left exactly as it was (its poses are bit-identical).

        A keyframe's points are triangulated at the poses of its neighbours, so an error of its
        position among them scales all of them alike, and their covariances - conditional on
        those poses - do not contain it.  That position is known to about one pixel sigma of
        parallax, whatever the number of landmarks: over 3,118 links of one run the scatter of
        the log scale about the links joining the same two stretches is 2.8 % where the weaker
        keyframe's baseline is 1-2 % of the depth and 0.6 % at 8 % or more, the product 0.0005 to
        0.0006 viewing depths (0.5-0.65 px of parallax, against a pixel sigma of 0.85) across that
        six-fold range, while the fits claimed 1.1 % and 0.2 %.  So each
        keyframe adds ``(sigma_px / f * depth / baseline)^2`` to the variance of the link's log
        scale: a revisit measured where the camera only turned says little about the unit.
    """
    c = config
    index_of = {kf.frame_id: k for k, kf in enumerate(trajectory.keyframes)}
    cache = {} if cache is None else cache
    measured: list[Loop] = []
    for link in links:
        limit = float("inf") if final else c.max_relative_sigma
        X_a, C_a, X_b, C_b = link_points(trajectory, link, cache, camera, config, limit)
        if X_a.shape[0] < c.loop_min_inliers:
            continue
        ka, kb = index_of[link.a], index_of[link.b]
        R_a, t_a = trajectory.keyframes[ka].pose.R, trajectory.keyframes[ka].pose.t
        R_b, t_b = trajectory.keyframes[kb].pose.R, trajectory.keyframes[kb].pose.t
        in_a, in_b = X_a @ R_a.T + t_a, X_b @ R_b.T + t_b
        measurement = loop.measure_similarity(
            in_a,
            np.einsum("ij,njk,lk->nil", R_a, C_a, R_a),
            in_b,
            np.einsum("ij,njk,lk->nil", R_b, C_b, R_b),
            c,
            total=final,
        )
        if measurement is None:
            continue
        if not final:
            measured.append((ka, kb, measurement))
            continue
        parallax = [
            triangulation_baseline(trajectory.keyframes, k)
            / float(np.median(np.linalg.norm(points, axis=1)))
            for k, points in ((ka, in_a), (kb, in_b))
        ]
        shared = sum((c.pixel_sigma_px / camera.fx / max(p, 1e-300)) ** 2 for p in parallax)
        measured.append((ka, kb, measurement.with_scale_variance(shared)))
    return measured


def _loop_edges(measured: list[Loop]) -> tuple[posegraph.Sim3, FloatArray]:
    """The measured similarities and the square roots of their information."""
    roots = np.zeros((len(measured), 7, 7))
    for e, (_, _, m) in enumerate(measured):
        w, V = np.linalg.eigh(0.5 * (m.information + m.information.T))
        roots[e] = np.sqrt(np.maximum(w, 0.0))[:, None] * V.T
    similarities = posegraph.Sim3(
        np.stack([m.rotation for _, _, m in measured]),
        np.stack([m.translation for _, _, m in measured]),
        np.array([m.scale for _, _, m in measured]),
    )
    return similarities, roots


def contradicts(trajectory: Trajectory, measured: list[Loop], variance: float) -> bool:
    """Does a revisit disagree with the map as it stands, beyond its own uncertainty?

    ``variance``: what the last closure found the loop edges' claims to be short by.  The test
    is the one that prunes edges at a solution: chi-square of seven degrees of freedom, 99 %.
    """
    if not measured:
        return False
    Z, roots = _loop_edges(measured)
    a, b = (np.array([m[k] for m in measured], np.int64) for k in (0, 1))
    nodes = posegraph.Sim3.rigid(
        np.stack([kf.pose.R for kf in trajectory.keyframes]),
        np.stack([kf.pose.t for kf in trajectory.keyframes]),
    )
    edges = posegraph.Edges(a, b, Z, roots, np.ones(a.size, bool))
    whitened = np.einsum("nij,nj->ni", roots, posegraph.residuals(nodes, edges))
    return bool(np.any(np.sum(whitened**2, axis=1) > posegraph.CHI2_7DOF_99 * variance))


def close_loops(
    trajectory: Trajectory,
    store: LandmarkStore,
    measured: list[Loop],
    depths: Sequence[float],
    camera: Camera,
    config: Config,
    diag: dict[str, float],
) -> bool:
    """Sim(3) pose graph over every keyframe: the measured chain and the verified revisits.

    Nodes are the keyframe poses as similarities (:mod:`posegraph`).  Chain edges join
    consecutive keyframes of a segment at their current relative pose; their
    information is the odometry's drift model - per keyframe a rotation random walk of
    ``graph_rotation_sigma_deg``, a log-scale random walk of ``graph_scale_sigma`` and a
    translation-direction error of the same angle over the step, floored at one pixel
    of the scene depth - so a loop's error is spread along the chain in proportion to
    the drift each step can hold.  There are no covisibility edges: measured from the
    drifted state they only add stiffness where they are dense and push the correction
    into the sparse stretches, which is how a correction steps.

    A loop edge is a link whose keyframes share landmarks: ``loop.measure_similarity``
    measures the similarity between the two cameras, scale included, with the precision
    its inliers achieved.  Loop edges carry a Huber kernel; an edge whose chi-square at
    the solution exceeds the 99 % quantile of seven degrees of freedom disagrees with
    the rest of the graph and is dropped, and the graph solved again.  Each connected
    component keeps its first keyframe fixed.

    The correction is applied as ORB-SLAM applies it: keyframe poses become
    ``[R | t / s]``; frames relative to a keyframe follow its new unit
    (:meth:`_rescale_relatives`); every landmark moves with the first keyframe that
    observed it, ``X* = S*^-1 S0 X``.  Returns True when a correction was applied.
    """
    c = config
    keyframes = trajectory.keyframes
    count = len(keyframes)
    if not c.close_loops or count < 3 or not measured:
        return False
    diag["loop_graph_measured"] = float(len(measured))
    if measured:
        # Genuine revisits share one calibration of the point covariances: their variance
        # factors form the bulk.  A factor beyond median + 3 robust deviations (in log)
        # is a fit the covariances cannot explain - a false revisit.
        factor = np.log(np.array([m.variance_factor for _, _, m in measured]))
        centre = float(np.median(factor))
        spread = 1.4826 * float(np.median(np.abs(factor - centre)))
        diag["loop_graph_variance_factor_p50"] = float(np.exp(centre))
        diag["loop_graph_variance_factor_p90"] = float(np.exp(np.percentile(factor, 90)))
        measured = [
            item for item, f in zip(measured, factor, strict=True) if f <= centre + 3.0 * spread
        ]
        diag["loop_graph_consistent"] = float(len(measured))
    if not measured:
        return False
    R0 = np.stack([kf.pose.R for kf in keyframes])
    t0 = np.stack([kf.pose.t for kf in keyframes])
    initial = posegraph.Sim3.rigid(R0, t0)
    # A relocalisation into another segment is a change of frame: no odometry across it.
    breaks = {first for first, _ in trajectory.regauged}
    chain = np.array(
        [
            k
            for k in range(count - 1)
            if keyframes[k].segment == keyframes[k + 1].segment and k + 1 not in breaks
        ],
        np.int64,
    )
    Z_chain = initial[chain + 1] @ initial[chain].inverse()
    step = np.linalg.norm(Z_chain.t, axis=1)  # = |c_k - c_{k+1}| for rigid poses
    depth = float(np.median(depths)) if depths else 1.0
    # Each step's drift is that of the evidence that measured it.  A keyframe step is fixed
    # by the tracks the two keyframes share, and Fisher information grows linearly with the
    # number of comparable independent observations, so its variance goes as 1 / shared;
    # normalised to the median step, which keeps the drift model's calibration (measured
    # against COLMAP at typical steps).  With one drift for every step the graph could not
    # tell a chain that broke from one that held: on one run a segment whose tracking broke
    # (175 shared tracks per step there) and a correct one (1,223 at the stretch concerned)
    # were equally stiff, and their loop edges bent the correct one with a 0.78 log-scale
    # step.
    tracks_of = {h.frame_id: h.ids for h in trajectory.history}
    shared = np.array(
        [
            np.intersect1d(
                tracks_of.get(keyframes[k].frame_id, np.empty(0, np.int64)),
                tracks_of.get(keyframes[k + 1].frame_id, np.empty(0, np.int64)),
                assume_unique=True,
            ).size
            for k in chain
        ],
        np.float64,
    )
    known = shared > 0
    typical = float(np.median(shared[known])) if np.any(known) else 1.0
    weakness = np.sqrt(typical / np.where(known, shared, typical))  # sigma factor per step
    sigma_r = float(np.radians(c.graph_rotation_sigma_deg))
    step_sigma_r = sigma_r * weakness
    sigma_t = np.sqrt((step_sigma_r * step) ** 2 + (c.pixel_sigma_px / camera.fx * depth) ** 2)
    L_chain = np.zeros((chain.size, 7, 7))
    L_chain[:, np.arange(3), np.arange(3)] = 1.0 / sigma_t[:, None]
    L_chain[:, np.arange(3, 6), np.arange(3, 6)] = (1.0 / step_sigma_r)[:, None]
    L_chain[:, 6, 6] = 1.0 / (c.graph_scale_sigma * weakness)
    diag["loop_graph_chain_shared_p10"] = float(np.percentile(shared, 10)) if shared.size else 0.0
    loop_a = np.array([a for a, _, _ in measured], np.int64)
    loop_b = np.array([b for _, b, _ in measured], np.int64)
    Z_loop, L_loop = _loop_edges(measured)
    keep = np.ones(len(measured), bool)
    solution: posegraph.Solution | None = None
    edges: posegraph.Edges | None = None
    # Variance component of the loop group (Foerstner): a loop edge's information is
    # conditional on the poses its points were triangulated from, so it misses the
    # common-mode error those poses share.  At the solution an honest 7-dof residual
    # has a median chi^2 of 6.35; the group is inflated until its median says so (only
    # inflated - at the solution the redundancy pulls the median below 6.35 even for
    # honest edges), and only then are inconsistent edges pruned.
    loop_variance = 1.0
    for _ in range(8):
        edges = posegraph.Edges(
            np.concatenate((chain, loop_a[keep])),
            np.concatenate((chain + 1, loop_b[keep])),
            posegraph.Sim3(
                np.concatenate((Z_chain.R, Z_loop.R[keep])),
                np.concatenate((Z_chain.t, Z_loop.t[keep])),
                np.concatenate((Z_chain.s, Z_loop.s[keep])),
            ),
            np.concatenate((L_chain, L_loop[keep] / np.sqrt(loop_variance))),
            np.concatenate((np.zeros(chain.size, bool), np.ones(int(keep.sum()), bool))),
        )
        graph = csr_matrix((np.ones(edges.a.size), (edges.a, edges.b)), shape=(count, count))
        _, component = connected_components(graph, directed=False)
        fixed = np.zeros(count, bool)
        fixed[np.unique(component, return_index=True)[1]] = True
        solution = posegraph.optimise(initial, edges, fixed)
        loop_chi2 = solution.chi2[chain.size :]
        excess = float(np.median(loop_chi2)) / posegraph.CHI2_7DOF_MEDIAN
        if excess > 1.1:
            loop_variance *= excess
            solution = None
            continue
        bad = loop_chi2 > posegraph.CHI2_7DOF_99
        if not bad.any():
            break
        keep[np.flatnonzero(keep)[bad]] = False
        solution = None
        if not keep.any():
            break
    diag["loop_graph_edges"] = float(np.count_nonzero(keep))
    diag["loop_graph_pruned"] = float(np.count_nonzero(~keep))
    diag["loop_graph_loop_variance"] = loop_variance
    if solution is None or edges is None:
        return False
    nodes = solution.nodes
    before = posegraph.residuals(initial, edges)[chain.size :]
    after = posegraph.residuals(nodes, edges)[chain.size :]
    diag["loop_graph_rotation_deg_before"] = float(
        np.degrees(np.median(np.linalg.norm(before[:, 3:6], axis=1)))
    )
    diag["loop_graph_rotation_deg_after"] = float(
        np.degrees(np.median(np.linalg.norm(after[:, 3:6], axis=1)))
    )
    diag["loop_graph_log_scale_before"] = float(np.median(np.abs(before[:, 6])))
    diag["loop_graph_log_scale_after"] = float(np.median(np.abs(after[:, 6])))
    diag["loop_graph_iterations"] = float(solution.iterations)
    log_scale = np.log(nodes.s)
    diag["loop_graph_scale_range"] = float(np.ptp(log_scale))
    if chain.size:
        diag["loop_graph_scale_step_max"] = float(
            np.max(np.abs(log_scale[chain + 1] - log_scale[chain]))
        )
    # Landmarks move with the first keyframe that observed them.
    keyframe_index = {kf.frame_id: k for k, kf in enumerate(keyframes)}
    oid, _, _, _, frame = trajectory.observations(
        store.ids, [h for h in trajectory.history if h.frame_id in keyframe_index]
    )
    if oid.size:
        order = np.lexsort((frame, oid))
        observed, first = np.unique(oid[order], return_index=True)
        rows = store.rows(observed)
        reference = np.array([keyframe_index[int(f)] for f in frame[order][first]], np.int64)
        inside = rows >= 0
        rows, reference = rows[inside], reference[inside]
        in_camera = np.einsum("nij,nj->ni", R0[reference], store.means[rows]) + t0[reference]
        R_new = nodes.R[reference]
        store.means[rows] = (
            np.einsum("nji,nj->ni", R_new, in_camera - nodes.t[reference])
            / nodes.s[reference][:, None]
        )
        M = np.einsum("nji,njk->nik", R_new, R0[reference]) / nodes.s[reference][:, None, None]
        store.covariances[rows] = np.einsum("nij,njk,nlk->nil", M, store.covariances[rows], M)
    for k, keyframe in enumerate(keyframes):
        trajectory.keyframes[k] = replace(
            keyframe,
            pose=Rigid(
                source=keyframe.pose.source,
                target=keyframe.pose.target,
                R=nodes.R[k],
                t=nodes.t[k] / nodes.s[k],
            ),
        )
    trajectory.rescale(1.0 / nodes.s)
    diag["loop_graph_applied"] = 1.0
    return True


def link_points(
    trajectory: Trajectory,
    link: loop.ImageLink,
    cache: KeypointCache,
    camera: Camera,
    config: Config,
    max_relative_sigma: float,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """The verified matches of a link that both visits reconstructed.

    One physical point per row, twice: ``(X_a, C_a, X_b, C_b)`` in the local
    coordinates of ``a``'s and of ``b``'s segment, with covariances; of the points known
    to ``max_relative_sigma`` of their depth on both sides (infinity: every determined one).
    """
    index_of = {kf.frame_id: k for k, kf in enumerate(trajectory.keyframes)}
    X_a, C_a, sigma_a = keypoint_points(
        trajectory.keyframes, index_of[link.a], cache, camera, config
    )
    X_b, C_b, sigma_b = keypoint_points(
        trajectory.keyframes, index_of[link.b], cache, camera, config
    )
    if X_a.shape[0] == 0 or X_b.shape[0] == 0 or link.matches.shape[0] == 0:
        empty = np.zeros((0, 3))
        return empty, np.zeros((0, 3, 3)), empty, np.zeros((0, 3, 3))
    ia, ib = link.matches[:, 0], link.matches[:, 1]
    both = (sigma_a[ia] <= max_relative_sigma) & (sigma_b[ib] <= max_relative_sigma)
    return X_a[ia[both]], C_a[ia[both]], X_b[ib[both]], C_b[ib[both]]


def apply_similarities(
    trajectory: Trajectory, store: LandmarkStore, transforms: dict[int, loop.Similarity]
) -> None:
    """Move whole segments: their keyframes, landmarks and the frames recorded against them.

    Segments absent from ``transforms`` stay.  Every reprojection is unchanged: camera
    coordinates scale with the segment (``loop.transform_pose``).
    """
    for index, keyframe in enumerate(trajectory.keyframes):
        if keyframe.segment in transforms:
            R, t = loop.transform_pose(
                keyframe.pose.R, keyframe.pose.t, transforms[keyframe.segment]
            )
            trajectory.keyframes[index] = replace(
                keyframe,
                pose=Rigid(source=keyframe.pose.source, target=keyframe.frame_id, R=R, t=t),
            )
    for segment, transform in transforms.items():
        mask = store.segment == segment
        store.means[mask] = loop.transform_points(store.means[mask], transform)
        store.covariances[mask] = loop.transform_covariances(store.covariances[mask], transform)
    trajectory.rescale(
        np.array([transforms.get(kf.segment, loop.IDENTITY)[1] for kf in trajectory.keyframes])
    )


def align_segments(
    trajectory: Trajectory,
    store: LandmarkStore,
    links: list[loop.ImageLink],
    camera: Camera,
    config: Config,
    diag: dict[str, float],
) -> bool:
    """Place whole segments by image-verified revisits instead of the motion bridge.

    ``links`` join keyframes of different segments (``_find_revisits``); they register
    each segment to the first one by a similarity transform (``loop.solve_alignment``),
    which is applied to the segment's keyframes, landmarks and the frames recorded
    relative to its keyframes; the caller rebuilds the map from the original evidence.
    Returns True when a transform was applied.
    """
    c = config
    keyframes = trajectory.keyframes
    diag["loop_segments"] = float(len({kf.segment for kf in keyframes}))
    if diag["loop_segments"] < 2:
        return False
    frames = [(kf.frame_id, kf.segment, kf.pose.R, kf.pose.origin_in_target()) for kf in keyframes]
    cache: KeypointCache = {}
    pairs = []
    for link in links:
        X_a, _, X_b, _ = link_points(trajectory, link, cache, camera, config, float("inf"))
        pairs.append(loop.LandmarkPairs(X_a, X_b))
    diag["loop_landmark_pairs"] = float(sum(pair.points_a.shape[0] for pair in pairs))
    alignment = loop.solve_alignment(
        frames,
        links,
        c,
        angle_sigma=float(c.pixel_sigma_px / max(camera.fx, 1e-9)),
        pairs=pairs,
    )
    agreeing = alignment.inliers
    diag["loop_links"] = float(len(links))
    diag["loop_agreeing_links"] = float(np.count_nonzero(agreeing))
    diag["loop_measured_segments"] = float(len(alignment.measured) - 1)
    for segment, (reach, count, sigma) in alignment.attempts.items():
        diag[f"loop_s{segment}_links"] = float(reach)
        diag[f"loop_s{segment}_agreeing"] = float(count)
        diag[f"loop_s{segment}_sigma_log_scale"] = sigma
    if len(alignment.measured) < 2:
        return False
    measured = [link for link, keep in zip(links, agreeing, strict=True) if keep]
    for name, transforms in (("before", {}), ("after", alignment.transforms)):
        rotation, direction = loop.link_residuals(frames, measured, transforms)
        diag[f"loop_rotation_deg_{name}"] = float(np.median(rotation))
        diag[f"loop_direction_deg_{name}"] = float(np.median(direction))
    for segment, transform in alignment.transforms.items():
        diag[f"loop_s{segment}_scale"] = transform[1]
        diag[f"loop_s{segment}_measured"] = float(segment in alignment.measured)
    apply_similarities(trajectory, store, alignment.transforms)
    diag["loop_applied"] = 1.0
    return True
