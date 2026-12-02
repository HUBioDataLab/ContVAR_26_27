"""Fit one approved condition; classification loss only and validation selection."""
from __future__ import annotations

import json
import random
import time

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, matthews_corrcoef,
                             precision_recall_fscore_support, roc_auc_score)
import torch
from torch.utils.data import DataLoader

from .data import model_inputs
from .model import PairedGODecoder, classification_loss, load_decoder
from .util import LABELS, utc_now, write_json


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def metrics(labels, prediction, scores, head):
    labels, prediction, scores = np.asarray(labels), np.asarray(prediction), np.asarray(scores)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, prediction, labels=[0, 1, 2], zero_division=0)
    result = dict(n=len(labels), macro_f1=float(f1.mean()), accuracy=float((labels == prediction).mean()),
                  balanced_accuracy=float(recall.mean()),
                  mcc=float(matthews_corrcoef(labels, prediction))
                  if len(np.unique(np.concatenate([labels, prediction]))) > 1 else 0.,
                  confusion_matrix=confusion_matrix(labels, prediction, labels=[0, 1, 2]).tolist())
    for i, name in enumerate(LABELS):
        target = labels == i
        result[name.lower()] = dict(precision=float(precision[i]), recall=float(recall[i]),
            f1=float(f1[i]), support=int(support[i]),
            auprc=float(average_precision_score(target, scores[:, i])) if target.any() else None,
            auroc=float(roc_auc_score(target, scores[:, i])) if target.any() and (~target).any() else None)
    aps = [result[n.lower()]["auprc"] for n in LABELS if result[n.lower()]["auprc"] is not None]
    result["macro_auprc"] = float(np.mean(aps)) if aps else None
    if head == "parallel":
        result["both_heads_positive_rate"] = float(((scores[:, 0] >= .5) & (scores[:, 1] >= .5)).mean())
        result["score_semantics"] = "independent sigmoid heads plus auxiliary neutral score; not normalized class probabilities"
    return result


@torch.no_grad()
def evaluate(model, loader, device, return_logits=False):
    model.eval()
    collected = {k: [] for k in ("label", "prediction", "scores", "logits", "row", "loss")}
    kit = getattr(model, "addon_kit", None)
    eff_head = "multiclass" if (kit is not None and kit.head_addon is not None) else model.head_kind
    for batch in loader:
        output = model(**model_inputs(batch, device))
        labels = batch["label"].to(device)
        loss = classification_loss(output, labels, eff_head, reduction="none")
        for name, value in dict(label=labels, prediction=output["prediction"], scores=output["scores"],
                                logits=output["logits"], row=batch["row"], loss=loss).items():
            array = value.detach().cpu().numpy()
            if not np.isfinite(array).all():
                raise FloatingPointError(f"Nonfinite evaluation {name}")
            collected[name].append(array)
    c = {k: np.concatenate(v) for k, v in collected.items()}

    def summarize(mask):
        out = metrics(c["label"][mask], c["prediction"][mask], c["scores"][mask], eff_head)
        out["classification_loss"] = float(c["loss"][mask].mean())
        return out

    result = summarize(np.ones(len(c["label"]), dtype=bool))
    frame = loader.dataset.frame.iloc[c["row"]].copy().reset_index(drop=True)
    for column in ("common_test", "seen_in_train", "multiple_labels_for_input"):
        mask = frame[column].astype(str).str.lower().eq("true").to_numpy()
        if mask.any():
            result[column] = summarize(mask)
        if column != "common_test" and (~mask).any():
            result["not_" + column] = summarize(~mask)
    if "is_combinatorial" in frame:
        combo = frame.is_combinatorial.astype(str).str.lower().eq("true").to_numpy()
        if combo.any():
            result["combinatorial"] = summarize(combo)
            if (~combo).any():
                result["single_substitution"] = summarize(~combo)
    for i, label in enumerate(LABELS):
        frame[f"score_{label.lower()}"] = c["scores"][:, i]
    frame["prediction"] = [LABELS[i] for i in c["prediction"]]
    frame["classification_loss"] = c["loss"]
    if return_logits:
        return result, frame, c["logits"]
    return result, frame


def atomic_torch_save(value, path):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def fit(condition, datasets, device, destination, settings, provenance, resume=False,
        addon_config=None, aux_store_state=None):
    seed = settings["seed"]
    destination.mkdir(parents=True, exist_ok=True)
    addons_active = addon_config is not None and addon_config.any_enabled()
    config_path = destination / "config.json"
    config = dict(seed=seed, condition=condition, settings=settings, provenance=provenance,
                  labels=list(LABELS), encoder_frozen=True, anc2vec_frozen=True,
                  reverse_penalty=bool(addons_active and addon_config.losses["reverse_consistency"]),
                  classification_only=not (addons_active and addon_config.uses_loss_addons()),
                  class_balancing=bool(addons_active and addon_config.losses["class_weights"]),
                  training_rows=len(datasets["train"]), validation_rows=len(datasets["val"]),
                  training_class_counts=np.bincount(datasets["train"].labels, minlength=3).tolist(),
                  checkpoint_selection="validation macro-F1 only; earliest epoch on ties",
                  parallel_decision="threshold .5; strongest positive head; neither -> NEUTRAL")
    if addons_active:
        config["addons_config"] = addon_config.to_dict()
        config["addons_fingerprint"] = addon_config.fingerprint()
        addon_config.save_resolved(destination / "resolved_addons_config.yaml")
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous != config:
            raise ValueError(f"Resume configuration/provenance mismatch: {destination}")
        if not resume:
            raise FileExistsError(destination)
        done = destination / "fit_results.json"
        if done.exists():
            print(f"RESUME_COMPLETE {condition['name']}", flush=True)
            return json.loads(done.read_text(encoding="utf-8"))
    else:
        write_json(config_path, config)
    seed_everything(seed)
    model = PairedGODecoder(input_dim=1280, go_dim=datasets["train"].store.go.dimension,
        width=settings["width"], heads=settings["attention_heads"], head=condition["head"],
        pair_mode=condition["pair_mode"], window_mode=condition["window_mode"],
        dropout=settings["dropout"]).to(device)
    addons_mod = None
    class_weights = class_priors = signed_aux_mask = ema = None
    if addons_active:
        from ._addons_bridge import contvar_addons as addons_mod
        if addon_config.uses_model_addons():
            model.addon_kit = addons_mod.AddonKit(
                addon_config,
                hidden_dim=settings["width"],
                go_dim=datasets["train"].store.go.dimension,
                input_dim=1280,
                anc2vec_lookup=addons_mod.extract_anc2vec_lookup(datasets["train"].store.go),
            ).to(device)
        class_weights, class_priors = addons_mod.compute_class_weights(
            datasets["train"].labels, power=addon_config.losses["class_weight_power"]
        )
        signed_aux_mask = addons_mod.build_signed_aux_mask(addon_config.active_aux_features(), device)
        if addon_config.losses["ema"]:
            ema = addons_mod.ModelEMA(model, decay=addon_config.losses["ema_decay"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    loaders = {s: DataLoader(ds, batch_size=settings["batch_size"], shuffle=s == "train", num_workers=0,
        generator=generator if s == "train" else None, pin_memory=str(device).startswith("cuda")) for s, ds in datasets.items()}
    history, best, stale, first_epoch, elapsed_before = [], -1., 0, 1, 0.
    if resume and (destination / "last.pt").exists():
        last = torch.load(destination / "last.pt", map_location="cpu", weights_only=True)
        if last["seed"] != seed:
            raise ValueError("Resume checkpoint seed mismatch")
        model.load_state_dict(last["state_dict"])
        optimizer.load_state_dict(last["optimizer"])
        history = json.loads((destination / "history.json").read_text(encoding="utf-8"))[:last["epoch"]]
        best, stale, first_epoch = last["best"], last["stale"], last["epoch"] + 1
        elapsed_before = last["elapsed_seconds"]
        torch.set_rng_state(last["torch_rng"])
        if str(device).startswith("cuda"):
            torch.cuda.set_rng_state_all(last["cuda_rng"])
        generator.set_state(last["loader_rng"])
    started = time.monotonic()
    for epoch in range(first_epoch, settings["epochs"] + 1):
        if stale >= settings["patience"]:
            break
        model.train()
        loss_sum = 0.
        for batch in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            inputs = model_inputs(batch, device)
            labels = batch["label"].to(device)
            if addons_active and addon_config.uses_loss_addons():
                eff_head = "multiclass" if (getattr(model, "addon_kit", None) is not None and model.addon_kit.head_addon is not None) else model.head_kind
                loss, _ = addons_mod.compute_total_loss(
                    model, inputs, labels, addon_config,
                    head_kind=eff_head, class_weights=class_weights,
                    class_priors=class_priors, signed_aux_mask=signed_aux_mask,
                )
            else:
                output = model(**inputs)
                eff_head = "multiclass" if (getattr(model, "addon_kit", None) is not None and model.addon_kit.head_addon is not None) else model.head_kind
                loss = classification_loss(output, labels, eff_head)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"])
            if not torch.isfinite(norm):
                raise FloatingPointError("Nonfinite gradient norm")
            optimizer.step()
            if ema is not None:
                ema.update(model)
            loss_sum += float(loss.detach()) * len(labels)
        if ema is not None:
            with ema.apply_to(model):
                validation, _ = evaluate(model, loaders["val"], device)
                state_to_save = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        else:
            validation, _ = evaluate(model, loaders["val"], device)
            state_to_save = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        history.append(dict(epoch=epoch, train_loss=loss_sum / len(datasets["train"]), validation=validation))
        write_json(destination / "history.json", history)
        if validation["macro_f1"] > best:
            best, stale = validation["macro_f1"], 0
            checkpoint = dict(format="contvar_mf_window7_v1", seed=seed, labels=list(LABELS), model_spec=model.spec,
                state_dict=state_to_save,
                epoch=epoch, validation_macro_f1=best, condition=condition, settings=settings,
                provenance=provenance, encoder_frozen=True,
                reverse_penalty=bool(addons_active and addon_config.losses["reverse_consistency"]))
            if addons_active:
                checkpoint["addons_config"] = addon_config.to_dict()
                checkpoint["addons_fingerprint"] = addon_config.fingerprint()
                if aux_store_state is not None:
                    checkpoint["aux_store_state"] = aux_store_state
            atomic_torch_save(checkpoint, destination / "best.pt")
        else:
            stale += 1
        atomic_torch_save(dict(seed=seed, state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
            optimizer=optimizer.state_dict(), epoch=epoch, best=best, stale=stale,
            torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if str(device).startswith("cuda") else [],
            loader_rng=generator.get_state(), elapsed_seconds=elapsed_before + time.monotonic() - started), destination / "last.pt")
        print(f"RUN {condition['number']:02d}/48 {condition['name']} epoch={epoch} "
              f"loss={history[-1]['train_loss']:.4f} val_F1={validation['macro_f1']:.4f} "
              f"elapsed={elapsed_before+time.monotonic()-started:.1f}s", flush=True)
    model, checkpoint = load_decoder(destination / "best.pt", device, anc2vec_table=datasets["train"].store.go)
    if addons_active:
        validation, prediction, val_logits = evaluate(model, loaders["val"], device, return_logits=True)
        if addon_config.evaluation["save_logits"]:
            np.save(destination / "val_logits.npy", val_logits)
        temperature = None
        val_probs_raw = addons_mod.softmax_np(val_logits) if val_logits.shape[-1] == 3 else None
        val_probs = val_probs_raw
        if addon_config.evaluation["temperature_scaling"] and val_logits.shape[-1] == 3:
            temperature = addons_mod.fit_temperature(val_logits, datasets["val"].labels)
            val_probs = addons_mod.apply_temperature(val_logits, temperature)
            checkpoint["temperature"] = temperature
            atomic_torch_save(checkpoint, destination / "best.pt")
        if addon_config.evaluation["diagnostics"] and val_probs is not None:
            val_diag = addons_mod.evaluate_full_diagnostics(
                val_probs, datasets["val"].labels, datasets["val"].frame,
                train_frame=datasets["train"].frame, raw_probs=val_probs_raw, temperature=temperature,
            )
            write_json(destination / "val_diagnostics.json", val_diag)
    else:
        validation, prediction = evaluate(model, loaders["val"], device)
    write_predictions(prediction, destination / "val_predictions.tsv", datasets["val"].store)
    result = dict(seed=seed, condition=condition, best_epoch=checkpoint["epoch"], epochs_run=len(history),
        parameter_count=sum(p.numel() for p in model.parameters()),
        seconds=elapsed_before + time.monotonic() - started, validation=validation,
        completed=utc_now(), training_rows=len(datasets["train"]), validation_rows=len(datasets["val"]))
    if addons_active:
        result["addons_fingerprint"] = addon_config.fingerprint()
        if "temperature" in checkpoint:
            result["val_temperature"] = checkpoint["temperature"]
    write_json(destination / "fit_results.json", result)
    if getattr(datasets["train"].store, "allow_combinatorial", False):
        (destination / "last.pt").unlink(missing_ok=True)
    return result


def write_predictions(frame, path, store):
    if getattr(store, "allow_combinatorial", False):
        # Embedding keys and other source fields remain joinable by sample_id.
        columns = ["sample_id", "protein_id", "mutations", "matched_go_id", "label", "label_idx",
                   "is_combinatorial", "augmented", "common_test", "common_key", "seen_in_train",
                   "multiple_labels_for_input", "prediction", "score_lof", "score_gof", "score_neutral",
                   "classification_loss"]
        frame = frame[columns]
    frame.to_csv(path, sep="\t", index=False)
