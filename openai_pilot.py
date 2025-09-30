#!/usr/bin/env python3
from openai import OpenAI
import pandas as pd
import time
import argparse
import sys
import random
from datetime import datetime

# =========================
# Prompt builders (UA/EN)
# =========================
def qa_prompt(s, r, o, lang="uk"):
    if str(lang).lower().startswith("uk"):
        return (
            "Відповідай «так» або «ні» на запитання про загальновідомий факт.\n"
            f"Питання: Чи {s} {r} {o}?\n"
            "Відповідь:"
        )
    # English forms
    r_low = str(r).strip().lower()
    if r_low in {"are", "made of", "located in"}:
        # 'made of' / 'located in' use 'Are {S} made of/located in {O}?'
        return f"Answer the commonsense question with yes or no.\nQuestion: Are {s} {r} {o}?\nAnswer:"
    if r_low in {"can"}:
        return f"Answer the commonsense question with yes or no.\nQuestion: Can {s} {o}?\nAnswer:"
    if r_low in {"have", "have property", "want to"}:
        return f"Answer the commonsense question with yes or no.\nQuestion: Do {s} {r} {o}?\nAnswer:"
    # Fallback
    return f"Answer the commonsense question with yes or no.\nQuestion: Do {s} {r} {o}?\nAnswer:"

def cg_prompt(s, r, o, lang="uk", cot="none"):
    if str(lang).lower().startswith("uk"):
        base = (
            "Створи коротке, фактичне речення відповідно до загальновідомих фактів "
            f"на основі ключових слів:\nКлючові слова: {s}, {r}, {o}\n"
        )
        if cot == "deductive":
            return base + "Подумай крок за кроком і поясни, а потім дай одне коротке речення-висновок.\nМіркування:\nРечення:"
        if cot == "related":
            return base + "Згадай пов’язаний правдивий факт, а потім дай одне коротке речення-висновок.\nПов'язаний факт:\nРечення:"
        return base + "Речення:"
    base = f"Write a short, factual sentence according to commonsense based on the keywords:\nKeywords: {s}, {r}, {o}\n"
    if cot == "deductive":
        return base + "Think step by step and explain why, then give one short concluding sentence.\nReasoning:\nSentence:"
    if cot == "related":
        return base + "State a related true fact, then give one short concluding sentence.\nRelated fact:\nSentence:"
    return base + "Sentence:"


# =========================
# Few-shot examples (UA/EN) — 10-pair packs
# =========================
FEWSHOT_QA = {
  "uk": [
    ("Питання: Чи дельфіни можуть плавати?\nВідповідь:", "так"),
    ("Питання: Чи поїзди можуть плавати?\nВідповідь:", "ні"),
    ("Питання: Чи помідори є фруктами?\nВідповідь:", "так"),
    ("Питання: Чи стільці є пристроями?\nВідповідь:", "ні"),
    ("Питання: Чи виделки мають зубці?\nВідповідь:", "так"),
    ("Питання: Чи тарілки мають колеса?\nВідповідь:", "ні"),
    ("Питання: Чи чашки виготовлені з пластику?\nВідповідь:", "так"),
    ("Питання: Чи камери виготовлені з тканини?\nВідповідь:", "ні"),
    ("Питання: Чи кухарі хочуть добре готувати?\nВідповідь:", "так"),
    ("Питання: Чи роботи хочуть спати?\nВідповідь:", "ні"),
  ],
  "en": [
    ("Question: Can dolphins swim?\nAnswer:", "yes"),
    ("Question: Can trains swim?\nAnswer:", "no"),
    ("Question: Are tomatoes fruits?\nAnswer:", "yes"),
    ("Question: Are chairs devices?\nAnswer:", "no"),
    ("Question: Do forks have tines?\nAnswer:", "yes"),
    ("Question: Do plates have wheels?\nAnswer:", "no"),
    ("Question: Are cups made of plastic?\nAnswer:", "yes"),
    ("Question: Are cameras made of fabric?\nAnswer:", "no"),
    ("Question: Do chefs want to cook well?\nAnswer:", "yes"),
    ("Question: Do robots want to sleep?\nAnswer:", "no"),
  ],
}

FEWSHOT_CG = {
  "uk": [
    ("Ключові слова: дельфіни, можуть, плавати\nРечення:", "Дельфіни можуть плавати."),
    ("Ключові слова: поїзди, можуть, плавати\nРечення:", "Поїзди не можуть плавати."),
    ("Ключові слова: помідори, є, фрукти\nРечення:", "Помідори є фруктами."),
    ("Ключові слова: стільці, є, пристрої\nРечення:", "Стільці не є пристроями."),
    ("Ключові слова: виделки, мають, зубці\nРечення:", "Виделки мають зубці."),
    ("Ключові слова: тарілки, мають, колеса\nРечення:", "Тарілки не мають коліс."),
    ("Ключові слова: чашки, виготовлені з, пластика\nРечення:", "Чашки виготовлені з пластика."),
    ("Ключові слова: камери, виготовлені з, тканини\nРечення:", "Камери не виготовлені з тканини."),
    ("Ключові слова: кухарі, хочуть, добре готувати\nРечення:", "Кухарі хочуть добре готувати."),
    ("Ключові слова: роботи, хочуть, спати\nРечення:", "Роботи не хочуть спати."),
  ],
  "en": [
    ("Keywords: dolphins, can, swim\nSentence:", "Dolphins can swim."),
    ("Keywords: trains, can, swim\nSentence:", "Trains cannot swim."),
    ("Keywords: tomatoes, are, fruits\nSentence:", "Tomatoes are fruits."),
    ("Keywords: chairs, are, devices\nSentence:", "Chairs are not devices."),
    ("Keywords: forks, have, tines\nSentence:", "Forks have tines."),
    ("Keywords: plates, have, wheels\nSentence:", "Plates do not have wheels."),
    ("Keywords: cups, made of, plastic\nSentence:", "Cups are made of plastic."),
    ("Keywords: cameras, made of, fabric\nSentence:", "Cameras are not made of fabric."),
    ("Keywords: chefs, want to, cook well\nSentence:", "Chefs want to cook well."),
    ("Keywords: robots, want to, sleep\nSentence:", "Robots do not want to sleep."),
  ],
}

# =========================
# Few-shot builder with reproducible shuffle + system guardrails
# =========================
def build_messages(task, prompt, shots, lang, seed=42):
    msgs = []
    # System message keeps answers tight and format-consistent
    if task == "qa":
        msgs.append({"role": "system", "content": "Be concise. Answer only 'yes' or 'no'."})
    else:
        msgs.append({"role": "system", "content": "Be concise. Provide the final answer after 'Sentence:' / 'Речення:' when applicable."})

    lang_key = "uk" if str(lang).lower().startswith("uk") else "en"
    pool = FEWSHOT_QA if task == "qa" else FEWSHOT_CG

    if shots > 0:
        examples = list(pool[lang_key])
        rnd = random.Random(seed)  # reproducible selection
        rnd.shuffle(examples)
        for u, a in examples[:min(shots, len(examples))]:
            msgs.append({"role": "user", "content": u})
            msgs.append({"role": "assistant", "content": a})

    msgs.append({"role": "user", "content": prompt})
    return msgs

# =========================
# Helpers: parsing & scoring
# =========================
NEG_UA = [
    " не ", " ні ", " жоден", " жодного", " жодна", " жодних", " жодної",
    " ніякий", " ніякого", " ніяка", " ніяких", " ані ", " ніяк"
]
NEG_EN = [
    " not ", " don't ", " doesn't ", " didn't ", " cannot ", " can't ", " never ", " no ",
    " neither ", " nor ", " without ", " unable to ", " isn't ", " aren't ", " won't ", " wouldn't ", " shouldn't "
]
YES_UA, NO_UA = {"так"}, {"ні"}
YES_EN, NO_EN = {"yes","y","yeah","yep"}, {"no","n","nope"}

def normalize_yn(text, lang="uk"):
    t = (" " + (text or "").lower() + " ").replace(".", " ").replace("!", " ")
    if str(lang).lower().startswith("uk"):
        if " так " in t: return "yes"
        if " ні "  in t: return "no"
        first = (t.strip().split() or [""])[0]
        if first in YES_UA: return "yes"
        if first in NO_UA:  return "no"
    else:
        if " yes " in t: return "yes"
        if " no "  in t: return "no"
        first = (t.strip().split() or [""])[0]
        if first in YES_EN: return "yes"
        if first in NO_EN:  return "no"
    return None

def has_negation(text, lang="uk"):
    t = " " + (text or "").lower() + " "
    cues = NEG_UA if str(lang).lower().startswith("uk") else NEG_EN
    return any(c in t for c in cues)

def extract_final_sentence(text, lang="uk", cot="none"):
    """For CoT runs, score only the final sentence after 'Sentence:'/'Речення:'."""
    if cot == "none" or not text:
        return (text or "").strip()
    marker = "Речення:" if str(lang).lower().startswith("uk") else "Sentence:"
    t = str(text)
    return t.split(marker)[-1].strip() if marker in t else t.strip()

# =========================
# OpenAI call with retries
# =========================
def chat(client, model, messages, temperature=0.0, max_tokens=64, retries=8):
    delay = 1.0
    last = None
    for _ in range(retries):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                top_p=1,
                max_tokens=max_tokens,
            )
            txt = (r.choices[0].message.content or "").strip()
            usage = getattr(r, "usage", None)
            u = {
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "total_tokens": getattr(usage, "total_tokens", None),
            }
            return txt, u
        except Exception as e:
            last = e
            time.sleep(delay)
            delay = min(30, delay * 2)
    raise last

# =========================
# Overlap warning (few-shot ↔ test items) — optional
# =========================
def warn_fewshot_overlap(df):
    test_vocab = set(df["subject"].astype(str).str.lower()) | set(df["object"].astype(str).str.lower())

    def pool_words(pairs):
        words = set()
        for u, a in pairs:
            words |= set(w.strip(" .,:;!?\"'()[]").lower() for w in (u + " " + a).split())
        return words

    leaks = {
        "QA/uk": test_vocab & pool_words(FEWSHOT_QA["uk"]),
        "QA/en": test_vocab & pool_words(FEWSHOT_QA["en"]),
        "CG/uk": test_vocab & pool_words(FEWSHOT_CG["uk"]),
        "CG/en": test_vocab & pool_words(FEWSHOT_CG["en"]),
    }
    for k, v in leaks.items():
        if v:
            print(f"[WARN] few-shot {k} shares tokens with test set (size {len(v)}). Check for potential leakage.")

# =========================
# Main
# =========================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="uk_triples_50.csv",
                    help="CSV with columns: subject,relation,object,label,language")
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--shots", type=int, default=2, choices=[0, 2, 10])
    ap.add_argument("--cot", default="none", choices=["none", "deductive", "related"])
    ap.add_argument("--max_items", type=int, default=50)
    ap.add_argument("--sleep", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42, help="Seed for item order and few-shot shuffling")
    args = ap.parse_args()

    # --- robust CSV read & validation ---
    required_cols = {"subject", "relation", "object", "label", "language"}
    try:
        # utf-8-sig handles BOM; sep=None + engine='python' auto-detects comma/semicolon/tab
        df = pd.read_csv(args.input, sep=None, engine="python", encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        sys.exit(f"CSV '{args.input}' is empty or malformed. Ensure it has a header and rows.")
    except FileNotFoundError:
        sys.exit(f"CSV '{args.input}' not found. Check the path/filename.")
    except Exception as e:
        sys.exit(f"Failed to read CSV '{args.input}': {e}")

    df.columns = [c.strip() for c in df.columns]
    missing = required_cols - set(df.columns)
    if missing:
        sys.exit(f"CSV is missing columns: {missing}. Expected header: subject,relation,object,label,language")

    if args.max_items and args.max_items > 0:
        df = df.head(args.max_items)

    # Randomize item order reproducibly
    df = df.sample(frac=1, random_state=args.seed).reset_index(drop=True)

    # Quick peek
    print(f"Loaded CSV with {len(df)} rows (shuffled). First 3 rows:\n{df.head(3).to_string(index=False)}\n")

    # Optional: warn about few-shot overlap with test vocab
    warn_fewshot_overlap(df)

    client = OpenAI()
    rows = []
    pt = ct = 0  # totals across all calls

    for _, rrow in df.iterrows():
        s = str(rrow["subject"]).strip()
        rel = str(rrow["relation"]).strip()
        o = str(rrow["object"]).strip()
        label = str(rrow["label"]).strip().lower()
        lang = str(rrow.get("language", "uk")).strip().lower()

        started_utc = datetime.utcnow().isoformat()

        # --- QA ---
        qa_p = qa_prompt(s, rel, o, lang)
        qa_msgs = build_messages("qa", qa_p, args.shots, lang, seed=args.seed)
        qa_txt, qa_u = chat(client, args.model, qa_msgs, temperature=0.0, max_tokens=10)
        qa_norm = normalize_yn(qa_txt, lang)
        qa_ok = (label == "positive" and qa_norm == "yes") or (label == "negative" and qa_norm == "no")

        # --- CG ---
        cg_p = cg_prompt(s, rel, o, lang, cot=args.cot)
        cg_msgs = build_messages("cg", cg_p, args.shots, lang, seed=args.seed)
        cg_txt_raw, cg_u = chat(client, args.model, cg_msgs, temperature=0.0, max_tokens=64)
        cg_txt = extract_final_sentence(cg_txt_raw, lang, args.cot)  # CoT-safe scoring
        neg = has_negation(cg_txt, lang)
        cg_ok = (neg if label == "negative" else not neg)

        finished_utc = datetime.utcnow().isoformat()

        # accumulate totals
        for u in (qa_u, cg_u):
            if u.get("prompt_tokens"): pt += u["prompt_tokens"]
            if u.get("completion_tokens"): ct += u["completion_tokens"]

        rows.append(dict(
            subject=s, relation=rel, object=o, label=label, language=lang,
            shots=args.shots, cot=args.cot, model=args.model,
            started_utc=started_utc, finished_utc=finished_utc,
            qa_prompt=qa_p, qa_output=qa_txt, qa_norm=qa_norm, qa_label_correct=qa_ok,
            qa_prompt_tokens=qa_u.get("prompt_tokens"), qa_completion_tokens=qa_u.get("completion_tokens"),
            cg_prompt=cg_p, cg_output_raw=cg_txt_raw, cg_output=cg_txt,
            cg_has_negation=neg, cg_label_correct=cg_ok,
            cg_prompt_tokens=cg_u.get("prompt_tokens"), cg_completion_tokens=cg_u.get("completion_tokens")
        ))
        time.sleep(args.sleep)

       # Save per-item outputs
    out = pd.DataFrame(rows)
    out.to_csv("results_raw.csv", index=False, encoding="utf-8-sig")

    # ---- Compute core metrics FIRST ----
    n = len(out)
    qa_tp = ((out.label == "positive") & (out.qa_label_correct)).sum()
    qa_tn = ((out.label == "negative") & (out.qa_label_correct)).sum()
    cg_tp = ((out.label == "positive") & (out.cg_label_correct)).sum()
    cg_tn = ((out.label == "negative") & (out.cg_label_correct)).sum()
    qa_acc = (qa_tp + qa_tn) / max(1, n)
    cg_acc = (cg_tp + cg_tn) / max(1, n)
    cns = (out.qa_label_correct == out.cg_label_correct).mean()
    bcr = ((out.qa_label_correct) & (~out.cg_label_correct)).mean()

    # ---- Extra metrics (now safe to compute/use) ----
    # BCR on the negative subset
    neg_mask = (out.label == "negative")
    bcr_neg = ((out.qa_label_correct) & (~out.cg_label_correct) & neg_mask).sum() / max(1, neg_mask.sum())

    # Per-relation breakdown (QA/CG acc, CG_TN on negatives, BCR overall & on negatives)
    def _acc(series_bool):
        return float(series_bool.mean()) if len(series_bool) else 0.0

    groups = []
    for rel, g in out.groupby("relation"):
        n_items = len(g)
        n_pos = int((g.label == "positive").sum())
        n_neg = int((g.label == "negative").sum())
        qa_acc_rel = _acc(g.qa_label_correct)
        cg_acc_rel = _acc(g.cg_label_correct)

        cg_tn_rel = float(((g.label == "negative") & (g.cg_label_correct)).sum() / n_neg) if n_neg > 0 else 0.0
        bcr_rel = float(((g.qa_label_correct) & (~g.cg_label_correct)).mean())
        bcr_rel_neg = float((
            (g.qa_label_correct) & (~g.cg_label_correct) & (g.label == "negative")
        ).sum() / n_neg) if n_neg > 0 else 0.0

        groups.append(dict(
            relation=rel,
            n=n_items, n_positive=n_pos, n_negative=n_neg,
            QA_Acc=round(qa_acc_rel*100, 2),
            CG_Acc=round(cg_acc_rel*100, 2),
            CG_TN_rate_neg=round(cg_tn_rel*100, 2),
            BCR_overall=round(bcr_rel*100, 2),
            BCR_neg=round(bcr_rel_neg*100, 2),
        ))

    pd.DataFrame(groups).sort_values("relation").to_csv(
        "results_by_relation.csv", index=False, encoding="utf-8-sig"
    )

    # One-line summary (now includes BCR_neg)
    pd.DataFrame([dict(
        n=n, shots=args.shots, cot=args.cot, model=args.model, seed=args.seed,
        QA_TP=int(qa_tp), QA_TN=int(qa_tn), QA_Acc=round(qa_acc * 100, 2),
        CG_TP=int(cg_tp), CG_TN=int(cg_tn), CG_Acc=round(cg_acc * 100, 2),
        Consistency=round(cns * 100, 2),
        BeliefConflictRate=round(bcr * 100, 2),
        BeliefConflictRate_Neg=round(bcr_neg * 100, 2),
        prompt_tokens=pt, completion_tokens=ct, total_tokens=pt + ct
    )]).to_csv("results_metrics.csv", index=False, encoding="utf-8-sig")

    print("Done. See results_raw.csv, results_by_relation.csv and results_metrics.csv")
    print(f"Tokens total: {pt+ct} | prompt: {pt} | completion: {ct}")


if __name__ == "__main__":
    main()
