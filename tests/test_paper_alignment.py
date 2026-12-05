from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.io
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aergt.config import load_config
from aergt.data.scalers import load_standardizer
from aergt.figures import simple_plots
from aergt.interpretability.readout import recovery_readout_folds
from aergt.interpretability.roi_analysis import fold_normalize
from aergt.models import AERGT
from aergt.training.runner import _model_kwargs, train_from_config


def test_residual_modes_use_the_declared_projection() -> None:
    current_config = load_config(ROOT / "configs" / "full_model.yaml")
    release_training_config = load_config(ROOT / "configs" / "released_model.yaml")
    release_config = load_config(ROOT / "configs" / "paper_trained_inference.yaml")
    assert not _model_kwargs(current_config)["residual_from_input"]
    assert _model_kwargs(release_config)["residual_from_input"]
    assert _model_kwargs(release_training_config) == _model_kwargs(release_config)

    x = torch.randn(2, 4, 6)
    adjacency = torch.eye(4).repeat(2, 1, 1)
    for legacy in (False, True):
        model = AERGT(num_nodes=4, hidden_dim=8, num_heads=2, num_layers=1,
                      transformer_dropout=0.0, residual_from_input=legacy).eval()
        embedded = model.node_embedding(x)
        residual = model.res_proj(x) if legacy else embedded
        topology = model.topo_proj(model.normalize_adjacency(adjacency) @ embedded)
        torch.testing.assert_close(model.encode_nodes(x, adjacency), topology + model.transformer(embedded) + residual)
        assert ("res_proj.weight" in model.state_dict()) == legacy


def test_fig7_ranks_each_panel_from_centered_fold_values(tmp_path, monkeypatch) -> None:
    output_dir = tmp_path / "interpretability"
    output_dir.mkdir()
    readout = np.stack([fold_normalize(np.array(row)) for row in ([1, 3, 2, 0], [1, 4, 2, -1])])
    drops = np.array([[3, 1, 4, 2], [4, 1, 5, 2]], dtype=float)
    contrast = (readout / 2).tolist()
    summary = {
        "interaction_contrast": (np.ones((4, 4)) - np.eye(4)).tolist(),
        "per_fold": {
            "readout_by_state": {"recovery": readout.tolist()},
            "mask_recovery_f1_drop_pp": drops.tolist(),
            "readout_contrasts": {"recovery_minus_baseline": contrast, "recovery_minus_seizure": contrast},
        },
    }
    (output_dir / "interpretability_summary.json").write_text(json.dumps(summary), encoding="utf-8")

    def inspect_figure(figure, directory, name):
        readout_ax, masking_ax = figure.axes[:2]
        assert [tick.get_text() for tick in readout_ax.get_yticklabels()] == ["BCR", "RSL", "M2L", "MFR"]
        assert [tick.get_text() for tick in masking_ax.get_xticklabels()] == ["RSL", "M2L", "MFR", "BCR"]
        mean_markers = next(points for points in readout_ax.collections if points.get_label() == "Across-fold mean")
        displayed_means = mean_markers.get_offsets()[:, 0]
        np.testing.assert_allclose(displayed_means, readout.mean(axis=0)[[1, 2, 0, 3]])
        simple_plots.plt.close(figure)
        return directory / name

    monkeypatch.setattr(simple_plots, "_save", inspect_figure)
    simple_plots.plot_roi_attention_summary(tmp_path, top_k=2)
    plotted = pd.read_csv(tmp_path / "figures" / "fig7_roi_values.csv")
    np.testing.assert_allclose(plotted["readout_mean"], readout.mean(axis=0))
    np.testing.assert_allclose(plotted["masking_drop_pp_mean"], drops.mean(axis=0))
    assert plotted["readout_mean"].sum() == pytest.approx(0.0)


def test_fig7_rejects_shifted_readout_values() -> None:
    summary = {
        "per_fold": {
            "readout_by_state": {"recovery": [[-0.74, 1.26], [-0.74, 1.26]]},
            "mask_recovery_f1_drop_pp": [[1.0, 2.0], [3.0, 4.0]],
        }
    }
    with pytest.raises(ValueError, match="centered across ROIs"):
        recovery_readout_folds(summary)


def test_nb_standardization_and_pretraining_exclude_held_out_batch(tmp_path) -> None:
    batch_of = {"Mouse 1": "NB1", "Mouse 2": "NB2"}
    for folder in ("raw_nb", "pseudo"):
        (tmp_path / folder).mkdir()
    for i, (mouse, batch) in enumerate(batch_of.items()):
        for label in (0, 1):
            sample = {
                "NodeFeats": np.full((4, 6), 10 * i + label, dtype=np.float32),
                "Adjacency": np.eye(4, dtype=np.float32),
                "WindowIndex": label + 1,
            }
            name = f"{batch}_{label}.mat"
            scipy.io.savemat(tmp_path / "raw_nb" / name, {"AERT_Sample": dict(sample, MouseID=mouse, Label=-1)})
            scipy.io.savemat(tmp_path / "pseudo" / name, {"AERT_Sample": dict(sample, MouseID=batch, Label=label)})

    cfg = load_config(ROOT / "configs" / "full_model.yaml")
    cfg["project"]["output_dir"] = "run"
    cfg["data"].update(pretrain_dir="raw_nb", labeled_dir="pseudo")
    cfg["model"].update(num_nodes=4, num_classes=2, class_names=["Early", "Late"], hidden_dim=8, num_heads=2, num_layers=1)
    cfg["training"].update(num_folds=2, pretrain_epochs=1, finetune_epochs=1)
    cfg["hardware"]["device"] = "cpu"
    manifest = train_from_config(cfg, repo_root=tmp_path, pretraining_group_by_subject=batch_of)

    for fold in manifest["folds"]:
        held_out = fold["test_subjects"][0]
        expected_mouse = "Mouse 2" if held_out == "NB1" else "Mouse 1"
        assert fold["pretrain_subjects"] == fold["scaler_subjects"] == [expected_mouse]
        assert fold["pretrain_samples"] == 2
        scaler = load_standardizer(tmp_path / "run" / fold["scaler_path"])
        np.testing.assert_allclose(scaler.mean_, 10.5 if held_out == "NB1" else 0.5)
