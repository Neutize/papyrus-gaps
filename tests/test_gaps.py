"""All inputs in this suite are invented. No challenge downloads or network."""

import itertools
import json
from dataclasses import replace

import numpy as np
import pytest
import tifffile
from defusedxml.common import DTDForbidden

from papyrus_gaps.data import load_image, normalize, validate_archive
from papyrus_gaps.evaluate import k_pairs, profile
from papyrus_gaps.features import features
from papyrus_gaps.gaps import Ends, Slab, split
from papyrus_gaps.match import Example, adjusted, choose, fit, suggest
from papyrus_gaps.nml import Scene, overlay, read_nml
from papyrus_gaps.review import save

ORIGIN = np.array([401, 903, 100])
SIZE = np.array([128, 80, 48])
SLAB = Slab(0, 465.0, 24.0)


def fiber(y):
    x = np.arange(0.0, 128.0, 4.0)
    return ORIGIN + np.column_stack((x, np.full_like(x, y), np.full_like(x, 20.0)))


def scene(*paths):
    return Scene(list(paths), ORIGIN, SIZE, 7.91, "micrometer", "demo")


def pixels():
    image = np.random.default_rng(6).integers(
        40, 145, tuple(SIZE[::-1]), dtype=np.uint8
    )
    image[19:22, 14:17, :] = 201
    return image


class Sure:
    n_features_in_ = 83

    @staticmethod
    def decision_function(x):
        return np.full(len(x), 6.0)


def test_changing_identity_does_not_change_observations_or_scores():
    # Same survey, two different ways through a fully hidden band.
    a, b = fiber(15), fiber(29)
    first = scene(a, b)
    second = scene(np.vstack((a[:16], b[16:])), np.vstack((b[:16], a[16:])))
    ends, y = split(first, SLAB)
    others, z = split(second, SLAB)
    assert y.matches == {0: 0, 1: 1} and z.matches == {0: 1, 1: 0}
    assert len(y.paths) == 2
    for p, q in zip(ends.left + ends.right, others.left + others.right, strict=True):
        assert np.array_equal(p, q)
        assert not np.any((p[:, 0] > SLAB.low) & (p[:, 0] < SLAB.high))
    x = normalize(pixels())
    f = features(SLAB, ends, x, ORIGIN)
    g = features(SLAB, others, x, ORIGIN)
    assert all(np.array_equal(l, r) for l, r in zip(f, g, strict=True))
    assert f[1].shape[1] == 83 and np.isfinite(f[1]).all()


def test_hidden_vertex_positions_and_order_do_not_change_inputs():
    a, b = fiber(15), fiber(37)
    changed = a.copy()
    changed[(a[:, 0] > SLAB.low) & (a[:, 0] < SLAB.high), 2] += 7
    ends, truth = split(scene(a, b), SLAB)
    other, oracle = split(scene(b[::-1], changed[::-1]), SLAB)
    assert truth.matches == oracle.matches
    assert not np.array_equal(truth.paths[0, 0], oracle.paths[0, 0])
    for p, q in zip(ends.left + ends.right, other.left + other.right, strict=True):
        assert np.array_equal(p, q)


def test_disjoint_and_terminating_pieces_are_not_labeled_positive():
    f = fiber(15)
    ends, y = split(scene(f[:14], f[19:]), SLAB)
    assert not y.matches and len(ends.left) == len(ends.right) == 1
    gaps, y = split(scene(f[:13], f[19:21]), SLAB)
    assert len(gaps.left) == 1 and not gaps.right and y.crossings == 0
    missing = scene(np.vstack((f[:14], f[19:])))
    _, z = split(missing, SLAB)
    assert z.matches == {0: 0} and len(z.paths[0, 0]) == 2


def test_out_of_box_breaks_connectivity():
    f = fiber(15)
    f[15, 1] = ORIGIN[1] - 1
    ends, truth = split(scene(f), SLAB)
    assert not truth.matches and len(ends.left) == len(ends.right) == 1


def test_repeated_crossings_preserve_both_tips():
    f, g = fiber(15), fiber(35)
    _, truth = split(scene(np.vstack((f, g[::-1]))), SLAB)
    assert len(truth.matches) == truth.crossings == 2
    assert len(set(truth.matches.values())) == 2


def test_empty_and_unreasonable_slabs():
    data = scene(fiber(15)[:14])
    out = suggest(Sure(), data, pixels(), SLAB)
    assert out.candidates == 0 and not out.links and out.lines.shape == (0, 29, 3)
    for axis, center, width in [
        (4, 1.0, 2.0),
        (0, 0.0, 1.0),
        (0, 465.0, 0.0),
        (1, float("nan"), 6.0),
    ]:
        with pytest.raises(ValueError):
            split(data, Slab(axis, center, width))


def test_non_candidate_set_does_not_manufacture_a_link():
    a = fiber(10)[:14]
    b = fiber(15)[19:]
    # Both face away from one another.
    x, y = features(SLAB, Ends([a], [b[::-1]]), pixels(), ORIGIN)
    assert x.shape == (0, 2) and y.shape == (0, 83)


def test_competition_at_either_endpoint_abstains():
    z = np.array([[5.0, 4.9, -np.inf], [-np.inf, -2.0, 4.0]])
    for x in (z, z.T):
        choices = choose(x, 3.5)
        assert len(choices) == 1 and choices[0].raw == 4.0
        assert choose(x, 6.0) == []
    assert choose(np.array([[-2.0, -1.0]]), 0.0) == []
    assert choose(np.array([[4.0]]))[0].score == 4.0
    assert choose(np.array([[-np.inf]])) == []
    assert np.allclose(adjusted(z)[0], adjusted(z.T)[0].T)
    for d in (np.nan, np.inf):
        with pytest.raises(ValueError):
            choose(np.array([[d]]))
    with pytest.raises(ValueError):
        choose(z, -1)


@pytest.mark.parametrize("size", [(2, 4), (4, 2), (3, 3), (1, 4)])
def test_equal_budget_matching_by_exhaustive_search(size):
    a, b = size
    mat = np.random.default_rng(43).normal(size=size)
    for k in range(min(a, b) + 1):
        chosen = k_pairs(mat, k)
        best = min(
            sum(mat[i, j] for i, j in zip(left, right, strict=True))
            for left in itertools.combinations(range(a), k)
            for right in itertools.permutations(range(b), k)
        )
        assert (
            len(chosen)
            == len({i for i, _ in chosen})
            == len({j for _, j in chosen})
            == k
        )
        assert sum(mat[i, j] for i, j in chosen) == pytest.approx(best)


def test_global_selection_is_not_greedy():
    z = np.array([[5.0, 4.8], [4.7, -2.0]])
    assert {(r.left, r.right) for r in choose(z, 0.0)} == {(0, 1), (1, 0)}
    assert choose(z, 3.5) == []


def test_translation_preserves_pair_features():
    ends, _ = split(scene(fiber(15), fiber(39)), SLAB)
    shift = np.array([123, 450, 201])
    moved = Ends([p + shift for p in ends.left], [p + shift for p in ends.right])
    x = normalize(pixels())
    idx, orig = features(SLAB, ends, x, ORIGIN)
    ij, new = features(
        replace(SLAB, center=SLAB.center + shift[0]), moved, x, ORIGIN + shift
    )
    assert np.array_equal(idx, ij)
    assert np.allclose(orig, new, atol=1.0e-5)


def test_nml_overlay_does_not_modify_or_copy_original_ids(tmp_path):
    source = overlay(scene(), [("not-for-export", fiber(15))])
    study = read_nml(source)
    result = suggest(Sure(), study, pixels(), SLAB)
    assert len(result.links) == 1
    line = result.lines[0]
    assert np.allclose(line[0], result.ends.left[0][0])
    assert np.allclose(line[-1], result.ends.right[0][0])
    assert (
        np.isfinite(line).all()
        and (line >= ORIGIN).all()
        and (line < ORIGIN + SIZE).all()
    )
    dest = tmp_path / "output"
    save(study, result, dest, 3.5, demo=True)
    raw = (dest / "review.nml").read_bytes()
    assert b"not-for-export" not in raw and b"gap-0001" in raw
    assert len(read_nml(raw).paths) == 1
    assert len(read_nml((dest / "visible.nml").read_bytes()).paths) == 2
    assert (
        json.loads((dest / "review.json").read_text())["proposals"][0]["start_xyz"]
        == line[0].tolist()
    )
    with pytest.raises(FileExistsError):
        save(study, result, dest, 3.5)
    assert (dest / "review.nml").read_bytes() == raw


def test_nml_invalid_inputs():
    data = overlay(scene(), [("row", fiber(15))])
    with pytest.raises(DTDForbidden):
        read_nml(b"<!DOCTYPE things><things/>")
    with pytest.raises(ValueError):
        read_nml(data.replace(b'x="7.91"', b'x="2.01"', 1))
    with pytest.raises(ValueError):
        read_nml(data, 1)
    with pytest.raises(ValueError):
        read_nml(data.replace(b'<offset x="0"', b'<offset x="2"', 1))
    with pytest.raises(ValueError):
        read_nml(data.replace(b'node id="2"', b'node id="1"', 1))
    with pytest.raises(ValueError):
        read_nml(data.replace(b'target="2"', b'target="99999"', 1))
    for dst in (3, 32):
        bad = data.replace(
            b"</edges>", f'<edge source="1" target="{dst}"/></edges>'.encode()
        )
        assert read_nml(bad).excluded == 1


def test_volume_and_archive_rejections(tmp_path):
    a = tmp_path / "test.tif"
    x = pixels()
    tifffile.imwrite(a, x, photometric="minisblack")
    assert np.array_equal(load_image(a, scene()), x)
    with pytest.raises(ValueError):
        load_image(a, replace(scene(), size=SIZE[::-1]))
    with pytest.raises(ValueError):
        load_image(a, scene(), global_zarr=True)
    with pytest.raises(ValueError):
        normalize(x * 0)
    with pytest.raises(ValueError):
        normalize(np.full((8, 8, 8), np.nan))
    with pytest.raises(ValueError):
        validate_archive(a)
    with pytest.raises(ValueError):
        fit([Example("s5_holdout", np.eye(2), np.array([0, 1]))])


def test_zarr_global_zyx(tmp_path):
    zarr = pytest.importorskip("zarr")
    index = np.array([7, 4, 5])
    shape = tuple(map(int, SIZE[::-1] + index[::-1]))
    a = tmp_path / "global.zarr"
    z = zarr.open_array(str(a), mode="w", shape=shape, dtype="u1", chunks=(24, 36, 60))
    z[5:, 4:, 7:] = pixels()
    box = replace(scene(), origin=index)
    assert np.array_equal(load_image(a, box, global_zarr=True), pixels())
    with pytest.raises(ValueError):
        load_image(a, box)
    with pytest.raises(ValueError):
        load_image(a, scene(), global_zarr=True)


def test_same_trajectory_different_sampling():
    a = fiber(5)
    b = np.array([a[0], a[-1]])
    assert profile(a, b).max() < 1.0e-9
    assert np.allclose(profile(a, b + [0.0, 1.0, 0.0]), 1.0)
