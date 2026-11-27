"""Benchmark automated catalog digitization against a hand-annotated
`.catproj.json` ground-truth project.

Usage:
    python tools/compare_autodetect.py <catalog.pdf> <ground_truth.catproj.json>
        [--pages 16-40] [--save-auto out.catproj.json] [--json report.json]

Reports:
  1. Product-level discovery & multi-page spread grouping vs ground truth.
  2. Bounding-box recall, precision, F1, and mean IoU across all annotated pages
     (both by role kind: table / image / text, and by exact schema role).
  3. Per-page diagnostic breakdown of any missed or extra regions.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from catalog_digitizer.models import Project  # noqa: E402
from catalog_digitizer.processing import batch, layout  # noqa: E402
from catalog_digitizer.schema import ROLE_MAP  # noqa: E402


def _match_boxes(gt_anns: list, pred_anns: list,
                 mode: str = "kind", iou_thresh: float = 0.30) -> dict:
    """Greedy maximum-overlap bipartite matching on a single page.

    `mode`:
      - "kind": match table<->table, image<->image, text<->text
      - "role": require exact `ann.role` match
      - "any":  pure geometric match regardless of role

    Because one auto-detected box sometimes merges two adjacent bullet lists or
    splits a drawing slightly differently, we consider a pair matched when
    `IoU >= iou_thresh` OR mutual containment `overlap_ratio >= 0.65`.
    """
    candidates = []
    for gi, g in enumerate(gt_anns):
        gk = ROLE_MAP[g.role].kind if g.role in ROLE_MAP else g.role
        for pi, p in enumerate(pred_anns):
            pk = ROLE_MAP[p.role].kind if p.role in ROLE_MAP else p.role
            if mode == "role" and g.role != p.role:
                continue
            if mode == "kind" and gk != pk:
                continue
            iou = layout.rect_iou(g.rect, p.rect)
            ov = layout.overlap_ratio(g.rect, p.rect)
            score = max(iou, ov * 0.75)
            if iou >= iou_thresh or ov >= 0.65:
                candidates.append((score, iou, ov, gi, pi))

    candidates.sort(reverse=True)
    matched_g: set[int] = set()
    matched_p: set[int] = set()
    pairs = []
    for _score, iou, ov, gi, pi in candidates:
        if gi in matched_g or pi in matched_p:
            continue
        matched_g.add(gi)
        matched_p.add(pi)
        pairs.append((gi, pi, iou, ov))

    # Secondary check: 1-to-many coverage (e.g. GT drew 2 separate CAD boxes
    # where auto-detect unified them into 1 box, or vice-versa). Count covered
    # GT / pred boxes with >65% containment so clean merges aren't miscounted.
    covered_g = set(matched_g)
    covered_p = set(matched_p)
    for gi, g in enumerate(gt_anns):
        if gi in covered_g:
            continue
        gk = ROLE_MAP[g.role].kind if g.role in ROLE_MAP else g.role
        for pi, p in enumerate(pred_anns):
            pk = ROLE_MAP[p.role].kind if p.role in ROLE_MAP else p.role
            if mode == "role" and g.role != p.role:
                continue
            if mode == "kind" and gk != pk:
                continue
            if layout.overlap_ratio(g.rect, p.rect) >= 0.65:
                covered_g.add(gi)
                covered_p.add(pi)

    return {
        "pairs": pairs,
        "matched_gt": covered_g,
        "matched_pred": covered_p,
        "unmatched_gt": [gt_anns[i] for i in range(len(gt_anns)) if i not in covered_g],
        "unmatched_pred": [pred_anns[i] for i in range(len(pred_anns)) if i not in covered_p],
    }


def evaluate(pdf_path: str, gt_path: str, page_spec: str | None = None,
             save_auto: str | None = None) -> dict:
    gt = Project.load(gt_path)
    gt.pdf_path = pdf_path

    # Determine evaluation scope: if the user hand-annotated up to `max_gt_page`
    # (e.g. pages 1..108 of a 244-page catalog), evaluate the contiguous span
    # `0..max_gt_page` unless `--pages` overrides it, so front-matter/divider
    # page rejection is ALSO tested!
    gt_pages_all = sorted({a.page for a in gt.annotations})
    if not gt_pages_all:
        raise RuntimeError("Ground-truth project has no annotations.")

    from catalog_digitizer.pdfcompat import fitz
    doc = fitz.open(pdf_path)
    page_count = doc.page_count
    doc.close()

    if page_spec:
        eval_pages = batch.parse_page_spec(page_spec, page_count)
    else:
        eval_pages = list(range(0, max(gt_pages_all) + 1))
    eval_page_set = set(eval_pages)

    # Note whether the human project ever used `title` or `feature_list` roles:
    # in many manual projects, users type the title in Ctrl+N (no `title` box)
    # and tag bullet lists as `description`.
    gt_roles_used = Counter(a.role for a in gt.annotations if a.page in eval_page_set)
    human_used_title_boxes = gt_roles_used["title"] > 0
    human_used_feature_list = gt_roles_used["feature_list"] > 0

    t0 = time.perf_counter()
    auto_proj, stats = batch.auto_populate_project(
        pdf_path,
        pages=eval_pages,
        supplier=gt.supplier,
        map_feature_lists_to_description=not human_used_feature_list,
        include_titles=True,
    )
    elapsed = time.perf_counter() - t0

    if save_auto:
        auto_proj.save(save_auto)

    # ---- 1. Product-level comparison ----
    gt_products = [
        p for p in gt.products
        if any(a.page in eval_page_set for a in gt.annotations_for_product(p.id))
    ]
    gt_by_key = {}
    for p in gt_products:
        k = batch.normalize_model_key(p.title)
        if k:
            gt_by_key.setdefault(k, []).append(p)

    auto_by_key = {}
    for p in auto_proj.products:
        k = batch.normalize_model_key(p.title)
        if k:
            auto_by_key.setdefault(k, []).append(p)

    matched_titles = sorted(set(gt_by_key) & set(auto_by_key))
    exact_page_sets = 0
    for k in matched_titles:
        gp = gt_by_key[k][0]
        ap = auto_by_key[k][0]
        g_pages = set(gt.pages_for_product(gp.id)) & eval_page_set
        a_pages = set(auto_proj.pages_for_product(ap.id)) & eval_page_set
        if g_pages == a_pages:
            exact_page_sets += 1

    # Also match products by primary datasheet page overlap even when OCR/font
    # differences slightly altered a title character.
    page_matched_products = 0
    for gp in gt_products:
        g_pages = set(gt.pages_for_product(gp.id)) & eval_page_set
        if any(set(auto_proj.pages_for_product(ap.id)) & g_pages
               for ap in auto_proj.products):
            page_matched_products += 1

    # ---- 2. Annotation / bounding-box comparison ----
    by_kind_tp = Counter()
    by_kind_gt = Counter()
    by_kind_pred = Counter()
    by_role_tp = Counter()
    by_role_gt = Counter()
    by_role_pred = Counter()
    all_ious = []
    missed_examples = []
    extra_examples = []

    all_active_pages = sorted(
        eval_page_set
        & ({a.page for a in gt.annotations} | {a.page for a in auto_proj.annotations})
    )

    for pno in all_active_pages:
        g_anns = [a for a in gt.annotations_for_page(pno)]
        p_anns = [
            a for a in auto_proj.annotations_for_page(pno)
            if human_used_title_boxes or a.role != "title"
        ]
        for a in g_anns:
            by_kind_gt[ROLE_MAP[a.role].kind] += 1
            by_role_gt[a.role] += 1
        for a in p_anns:
            by_kind_pred[ROLE_MAP[a.role].kind] += 1
            by_role_pred[a.role] += 1

        m_kind = _match_boxes(g_anns, p_anns, mode="kind")
        for gi, _pi, iou, _ov in m_kind["pairs"]:
            all_ious.append(iou)
        for gi in m_kind["matched_gt"]:
            by_kind_tp[ROLE_MAP[g_anns[gi].role].kind] += 1
        for a in m_kind["unmatched_gt"]:
            missed_examples.append({
                "page": pno + 1,
                "role": a.role,
                "kind": ROLE_MAP[a.role].kind,
                "rect": [round(v, 1) for v in a.rect],
            })
        for a in m_kind["unmatched_pred"]:
            extra_examples.append({
                "page": pno + 1,
                "role": a.role,
                "kind": ROLE_MAP[a.role].kind,
                "rect": [round(v, 1) for v in a.rect],
            })

        m_role = _match_boxes(g_anns, p_anns, mode="role")
        for gi in m_role["matched_gt"]:
            by_role_tp[g_anns[gi].role] += 1

    def _prf(tp: int, n_gt: int, n_pred_matched_basis: int) -> dict:
        rec = tp / n_gt if n_gt else 1.0
        # Cap precision numerator at n_pred so 1-to-many merges never exceed 1.0
        tp_p = min(tp, n_pred_matched_basis)
        prec = tp_p / n_pred_matched_basis if n_pred_matched_basis else 1.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        return {
            "gt": n_gt,
            "pred": n_pred_matched_basis,
            "matched": tp,
            "recall": round(rec, 4),
            "precision": round(prec, 4),
            "f1": round(f1, 4),
        }

    total_gt = sum(by_kind_gt.values())
    total_pred = sum(by_kind_pred.values())
    total_tp = sum(by_kind_tp.values())

    report = {
        "elapsed_sec": round(elapsed, 2),
        "sec_per_page": round(elapsed / max(1, len(eval_pages)), 3),
        "stats": stats,
        "products": {
            "gt_count": len(gt_products),
            "auto_count": len(auto_proj.products),
            "page_overlap_matched": page_matched_products,
            "exact_title_matched": len(matched_titles),
            "exact_page_spread_matched": exact_page_sets,
            "unmatched_gt_titles": [
                p.title for p in gt_products
                if batch.normalize_model_key(p.title) not in auto_by_key
            ],
            "extra_auto_titles": [
                p.title for p in auto_proj.products
                if batch.normalize_model_key(p.title) not in gt_by_key
            ],
        },
        "overall_kind": _prf(total_tp, total_gt, total_pred),
        "mean_iou": round(sum(all_ious) / len(all_ious), 4) if all_ious else 0.0,
        "by_kind": {
            k: _prf(by_kind_tp[k], by_kind_gt[k], by_kind_pred[k])
            for k in ("table", "image", "text")
        },
        "by_role": {
            r: _prf(by_role_tp[r], by_role_gt[r], by_role_pred[r])
            for r in sorted(set(by_role_gt) | set(by_role_pred))
        },
        "missed_gt_count": len(missed_examples),
        "extra_pred_count": len(extra_examples),
        "missed_gt_sample": missed_examples[:25],
        "extra_pred_sample": extra_examples[:25],
    }
    return report


def _print_report(rep: dict) -> None:
    st = rep["stats"]
    pr = rep["products"]
    ov = rep["overall_kind"]
    print(f"=== Auto-Digitize Benchmark ({rep['elapsed_sec']}s total, "
          f"{rep['sec_per_page']}s/page) ===")
    print(f"Pages scanned: {st['pages_scanned']}  |  Product pages: {st['product_pages']} "
          f"(hero spreads paired: {st['hero_pages_paired']})  |  "
          f"Non-product pages skipped: {st['pages_skipped']}")
    print()
    print("--- Products ---")
    print(f"  Ground-truth products : {pr['gt_count']}")
    print(f"  Auto-detected products: {pr['auto_count']}")
    print(f"  Page-matched products : {pr['page_overlap_matched']} / {pr['gt_count']} "
          f"({100 * pr['page_overlap_matched'] / max(1, pr['gt_count']):.1f}%)")
    print(f"  Exact title matched   : {pr['exact_title_matched']} / {pr['gt_count']} "
          f"({100 * pr['exact_title_matched'] / max(1, pr['gt_count']):.1f}%)")
    print(f"  Exact 2-page spreads  : {pr['exact_page_spread_matched']} / "
          f"{max(1, pr['exact_title_matched'])}")
    if pr["unmatched_gt_titles"]:
        print(f"  Unmatched GT titles   : {pr['unmatched_gt_titles'][:12]}")
    if pr["extra_auto_titles"]:
        print(f"  Extra Auto titles     : {pr['extra_auto_titles'][:12]}")
    print()
    print("--- Bounding-Box Accuracy (by kind: table / image / text) ---")
    print(f"  Overall  : Recall={ov['recall']*100:5.1f}%  "
          f"Precision={ov['precision']*100:5.1f}%  "
          f"F1={ov['f1']*100:5.1f}%  Mean IoU={rep['mean_iou']:.3f}  "
          f"(GT={ov['gt']}, Pred={ov['pred']}, Matched={ov['matched']})")
    for k, m in rep["by_kind"].items():
        print(f"  {k:<8s} : Recall={m['recall']*100:5.1f}%  "
              f"Precision={m['precision']*100:5.1f}%  "
              f"F1={m['f1']*100:5.1f}%  "
              f"(GT={m['gt']}, Pred={m['pred']}, Matched={m['matched']})")
    print()
    print("--- Breakdown by Exact Schema Role ---")
    for r, m in rep["by_role"].items():
        print(f"  {r:<18s} : Recall={m['recall']*100:5.1f}%  "
              f"Precision={m['precision']*100:5.1f}%  "
              f"F1={m['f1']*100:5.1f}%  "
              f"(GT={m['gt']}, Pred={m['pred']}, Matched={m['matched']})")
    if rep["missed_gt_sample"]:
        print("\n--- Sample Missed Ground-Truth Boxes ---")
        for ex in rep["missed_gt_sample"][:12]:
            print(f"  p.{ex['page']:<3d} {ex['role']:<18s} rect={ex['rect']}")
    if rep["extra_pred_sample"]:
        print("\n--- Sample Extra Auto-Detected Boxes ---")
        for ex in rep["extra_pred_sample"][:12]:
            print(f"  p.{ex['page']:<3d} {ex['role']:<18s} rect={ex['rect']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pdf", help="Path to the source catalog PDF")
    ap.add_argument("gt", help="Path to the hand-annotated .catproj.json")
    ap.add_argument("--pages", default=None,
                    help="1-based page range to evaluate (e.g. '16-40')")
    ap.add_argument("--save-auto", default=None,
                    help="Save the auto-generated Project to this .catproj.json")
    ap.add_argument("--json", default=None,
                    help="Write machine-readable benchmark report JSON")
    args = ap.parse_args()

    rep = evaluate(args.pdf, args.gt, page_spec=args.pages,
                   save_auto=args.save_auto)
    _print_report(rep)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
