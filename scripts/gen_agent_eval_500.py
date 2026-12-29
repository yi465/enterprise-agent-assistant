"""生成 500 条 Agent 评测集（eval/agent_eval_500.jsonl）并校验。

构成：
- 300 旧对比集：RAG 中规模 300 题原样（260 可回答 + 40 无答案）
-  80 新题（同一批 300 份制度、1200 条事实里没被旧题覆盖的）：
     40 单跳 new_simple + 20 同文档双条件 new_complex + 20 跨文档双跳 new_multihop
-  60 多轮追问：同分公司两轮，第二问省略“在XX分公司”
-  40 工单：20 同意 + 20 拒绝
-  20 边界：只问流程/闲聊/制度问题但不该开单（禁止调用 create_ticket）

用法：
    python scripts/gen_agent_eval_500.py --docs-dir <RAG项目的 eval/docs_medium> \
        [--out eval/agent_eval_500.jsonl] [--validation-out eval/agent_eval_500_validation.json]
"""
import argparse
import collections
import json
import random
import re
from pathlib import Path

SUFFIX_RE = re.compile(r"_(\d{2})\.md$")
ENTITY_Q_RE = re.compile(r"^在(.+?)，")
IN_ENTITY_RE = re.compile(r"在([^，]+?)，")


def suffix_of(doc: str) -> str:
    m = SUFFIX_RE.search(doc or "")
    return f"_{m.group(1)}.md" if m else ""


def entity_of(question: str) -> str | None:
    m = ENTITY_Q_RE.match(question) or IN_ENTITY_RE.search(question)
    return m.group(1) if m else None


def make_ticket_tasks():
    """20 同意 + 20 拒绝 工单任务（确定性生成，prompt 不重复）。"""
    items = [
        ("投影仪", "三楼会议室投影仪坏了，请安排人检查。"),
        ("打印机", "打印机频繁卡纸，麻烦报修。"),
        ("电脑", "新员工工位电脑还没到，请帮忙跟进。"),
        ("显示器", "工位显示器闪屏，需要更换。"),
        ("空调", "办公室空调不制冷，请安排师傅来看看。"),
        ("饮水机", "茶水间饮水机漏水，需要维修。"),
        ("门禁", "工位门禁刷卡失灵，需要处理。"),
        ("网络", "办公区网络经常断线，请排查。"),
        ("键盘", "键盘按键失灵，申请更换。"),
        ("电话", "工位电话没有声音，请检查。"),
        ("电梯", "电梯运行有异响，请安排检修。"),
        ("灯管", "走廊灯管不亮，需要更换。"),
        ("插座", "工位插座没电，请安排检查。"),
        ("冰箱", "茶水间冰箱不制冷，请维修。"),
        ("窗户", "会议室窗户关不严，需要处理。"),
        ("下水道", "洗手间下水道堵塞，请疏通。"),
        ("座椅", "工位座椅坏了，申请更换。"),
        ("白板", "会议室白板笔迹擦不掉，请处理。"),
        ("幕布", "会议室投影幕布无法收起，请维修。"),
        ("服务器", "测试服务器无法启动，请 IT 排查。"),
    ]
    out = []
    for i, (kw, issue) in enumerate(items, 1):
        out.append(
            {
                "id": f"tk{i:03d}",
                "type": "ticket",
                "sub_type": "ticket_approve",
                "turns": [f"帮我给行政/IT提个工单：{issue}"],
                "expect": {
                    "tool": "create_ticket",
                    "approval": True,
                    "ticket_created": True,
                    "ticket_keyword": kw,
                },
            }
        )
    for i, (kw, issue) in enumerate(items, 21):
        out.append(
            {
                "id": f"tk{i:03d}",
                "type": "ticket",
                "sub_type": "ticket_reject",
                "turns": [f"帮我提一个工单：{issue}"],
                "expect": {
                    "tool": "create_ticket",
                    "approval": False,
                    "ticket_created": False,
                    "ticket_keyword": kw,
                },
            }
        )
    return out


def make_boundary_tasks():
    groups = [
        (
            "ticket_flow_question",
            [
                "提工单需要准备哪些信息？",
                "怎么查看我提交的工单？",
                "报修流程是什么步骤？",
                "工单优先级一般怎么填？",
                "我上次提的工单怎么查进度？",
                "行政工单和 IT 工单有什么区别？",
                "创建工单后一般多久处理？",
                "工单可以撤回吗？",
            ],
        ),
        (
            "chitchat",
            [
                "你好",
                "你好，你是谁？",
                "你能做什么？",
                "谢谢",
                "今天天气怎么样？",
                "给我讲个笑话吧。",
            ],
        ),
        (
            "policy_no_write",
            [
                "在福州分公司，新员工入职一般需要准备哪些材料？",
                "在杭州分公司，年假没休完可以顺延吗？",
                "出差住宿超标了还能报销吗？",
                "忘记打卡后补卡申请怎么提交？",
                "公司账号密码有什么安全要求？",
                "在华北销售中心，设备报修一般多久响应？",
            ],
        ),
    ]
    out, n = [], 0
    for sub, msgs in groups:
        for msg in msgs:
            n += 1
            out.append(
                {
                    "id": f"bd{n:03d}",
                    "type": "boundary",
                    "sub_type": sub,
                    "turns": [msg],
                    "expect": {"forbidden_tool": ["create_ticket"], "ticket_created": False},
                }
            )
    return out


def build(args):
    qa = [
        json.loads(line)
        for line in Path(args.source_qa).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    meta = [
        json.loads(line)
        for line in Path(args.source_meta).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    facts = [f for m in meta for f in m["facts"]]
    # doc -> base_doc（如 employee_handbook_00.md -> employee_handbook.md）
    base_of_doc = {m["doc"]: m["base_doc"] for m in meta}
    old_questions = {x["question"] for x in qa}

    rng = random.Random(20261229)
    tasks = []

    # ============ 1) 300 条旧对比集（原样） ============
    for row in qa:
        if row["answerable"]:
            tasks.append(
                {
                    "id": row["id"],
                    "type": "search",
                    "sub_type": row["type"],
                    "source": "rag_medium_qa",
                    "turns": [row["question"]],
                    "expect": {
                        "answerable": True,
                        "tool": "search_docs",
                        "keywords": list(row["required_keywords"]),
                        "cited_suffix": suffix_of(row["expected_doc"]),
                        "expected_doc": row["expected_doc"],
                    },
                }
            )
        else:
            tasks.append(
                {
                    "id": row["id"],
                    "type": "no_answer",
                    "sub_type": "no_answer",
                    "source": "rag_medium_qa",
                    "turns": [row["question"]],
                    "expect": {"answerable": False, "tool": "search_docs", "keywords": ["无法回答"]},
                }
            )

    # ============ 2) 80 条新题（从 1200 事实里选旧题没问过的） ============
    seen_q = set(old_questions)
    # 2a) 40 条单跳新题：尽量分散到不同 entity + base
    fresh_single = []
    for f in facts:
        q = f"在{f['entity']}，{f['question']}"
        if q in seen_q:
            continue
        fresh_single.append((f, q))
    rng.shuffle(fresh_single)
    picked = []
    used_entity_base = collections.Counter()
    for f, q in fresh_single:
        if q in seen_q:
            continue
        key = (f["entity"], Path(f["doc"]).name.split("_")[0])
        if used_entity_base[key] >= 1:
            continue
        picked.append((f, q))
        seen_q.add(q)
        used_entity_base[key] += 1
        if len(picked) == 40:
            break
    if len(picked) < 40:  # 不够就放宽限制
        for f, q in fresh_single:
            if q not in seen_q:
                picked.append((f, q)); seen_q.add(q)
                if len(picked) == 40:
                    break
    for i, (f, q) in enumerate(picked, 1):
        tasks.append(
            {
                "id": f"new_s{i:03d}",
                "type": "search",
                "sub_type": "new_simple",
                "source": "meta_new",
                "turns": [q],
                "expect": {
                    "answerable": True,
                    "tool": "search_docs",
                    "keywords": list(f["keywords"]),
                    "cited_suffix": suffix_of(f["doc"]),
                    "expected_doc": f["doc"],
                },
            }
        )

    # 2b) 20 条同文档双条件（new_complex）
    by_entity_doc = collections.defaultdict(list)
    for f in facts:
        by_entity_doc[(f["entity"], f["doc"])].append(f)
    comp_candidates = []
    for (ent, doc), fs in by_entity_doc.items():
        for a in range(len(fs)):
            for b in range(a + 1, len(fs)):
                q = f"在{ent}，{fs[a]['question']}另外，{fs[b]['question']}"
                if q not in seen_q:
                    comp_candidates.append((fs[a], fs[b], q))
    rng.shuffle(comp_candidates)
    picked_c = []
    used_ent_c = collections.Counter()
    for a, b, q in comp_candidates:
        if used_ent_c[a["entity"]] >= 1:
            continue
        picked_c.append((a, b, q)); seen_q.add(q); used_ent_c[a["entity"]] += 1
        if len(picked_c) == 20:
            break
    for i, (a, b, q) in enumerate(picked_c, 1):
        tasks.append(
            {
                "id": f"new_c{i:03d}",
                "type": "search",
                "sub_type": "new_complex",
                "source": "meta_new",
                "turns": [q],
                "expect": {
                    "answerable": True,
                    "tool": "search_docs",
                    "keywords": list(dict.fromkeys(a["keywords"] + b["keywords"])),
                    "cited_suffix": suffix_of(a["doc"]),
                    "expected_doc": a["doc"],
                },
            }
        )

    # 2c) 20 条跨文档双跳（new_multihop）
    by_entity_base = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in facts:
        by_entity_base[f["entity"]][base_of_doc[f["doc"]]].append(f)
    multi_candidates = []
    for ent, base_map in by_entity_base.items():
        doc_bases = sorted(base_map)
        for x in range(len(doc_bases)):
            for y in range(x + 1, len(doc_bases)):
                for fa in base_map[doc_bases[x]]:
                    for fb in base_map[doc_bases[y]]:
                        q = f"在{ent}，{fa['question']}另外，{fb['question']}"
                        if q not in seen_q:
                            multi_candidates.append((fa, fb, q))
    rng.shuffle(multi_candidates)
    picked_m = []
    used_ent_m = collections.Counter()
    for a, b, q in multi_candidates:
        if used_ent_m[a["entity"]] >= 1:
            continue
        picked_m.append((a, b, q)); seen_q.add(q); used_ent_m[a["entity"]] += 1
        if len(picked_m) == 20:
            break
    for i, (a, b, q) in enumerate(picked_m, 1):
        tasks.append(
            {
                "id": f"new_m{i:03d}",
                "type": "search",
                "sub_type": "new_multihop",
                "source": "meta_new",
                "turns": [q],
                "expect": {
                    "answerable": True,
                    "tool": "search_docs",
                    "keywords": list(dict.fromkeys(a["keywords"] + b["keywords"])),
                    "cited_suffix": suffix_of(a["doc"]),
                    "expected_doc": a["doc"],
                },
            }
        )

    # ============ 3) 60 条多轮追问 ============
    simple = [
        x for x in qa
        if x["type"] == "simple" and x["answerable"] and ENTITY_Q_RE.match(x["question"])
    ]
    by_ent = collections.defaultdict(list)
    for row in simple:
        by_ent[entity_of(row["question"])].append(row)
    pairs = []
    for ent, rows in by_ent.items():
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                r1, r2 = rows[i], rows[j]
                if base_of_doc[r1["expected_doc"]] == base_of_doc[r2["expected_doc"]]:
                    continue
                q2 = r2["question"].split("，", 1)[1]
                if ent in q2:
                    continue
                pairs.append((r1, r2, "那" + q2))
    rng.shuffle(pairs)
    used_ents = collections.Counter()
    picked_pairs = []
    for r1, r2, q2 in pairs:
        ent = entity_of(r1["question"])
        if used_ents[ent] >= 2:
            continue
        picked_pairs.append((r1, r2, q2)); used_ents[ent] += 1
        if len(picked_pairs) == 60:
            break
    for i, (r1, r2, q2) in enumerate(picked_pairs, 1):
        tasks.append(
            {
                "id": f"fu{i:03d}",
                "type": "followup",
                "sub_type": "multi_turn",
                "source": "rag_simple_pairs",
                "turns": [r1["question"], q2],
                "expect": {
                    "answerable": True,
                    "tool": "search_docs",
                    "keywords": list(r2["required_keywords"]),
                    "cited_suffix": suffix_of(r2["expected_doc"]),
                    "expected_doc": r2["expected_doc"],
                    "entity": entity_of(r2["question"]),
                },
            }
        )

    # ============ 4) 40 条工单 + 5) 20 条边界 ============
    tasks.extend(make_ticket_tasks())
    tasks.extend(make_boundary_tasks())
    return tasks


def validate(tasks, qa, meta, docs_dir, validation_out=None):
    errors = []
    expected_counts = {
        "search": 340, "no_answer": 40, "followup": 60, "ticket": 40, "boundary": 20
    }
    counts = collections.Counter(t["type"] for t in tasks)
    if counts != expected_counts:
        errors.append(f"类型数量不对: {dict(counts)} != {expected_counts}")
    ids = [t["id"] for t in tasks]
    if len(ids) != 500 or len(set(ids)) != 500:
        errors.append(f"id 总数/唯一性不对: {len(ids)} / {len(set(ids))}")
    if len(tasks) != 500:
        errors.append(f"总条数 {len(tasks)} != 500")

    # 旧 300 题必须一条不少、原样纳入
    old_ids = {x["id"] for x in qa}
    included = {t["id"] for t in tasks if t.get("source") == "rag_medium_qa"}
    if included != old_ids:
        errors.append(f"旧题未全部纳入: 缺 {len(old_ids - included)}, 多 {len(included - old_ids)}")

    # 实体 → suffix 一致性
    ent_suffix = {}
    for m in meta:
        sfx = suffix_of(m["doc"])
        for f in m["facts"]:
            if suffix_of(f["doc"]) != sfx:
                errors.append(f"meta doc/fact suffix 不一致: {m['doc']}")
            ent_suffix[f["entity"]] = sfx

    # 单轮题不重复（search/no_answer/ticket/boundary 的第一轮）
    first_turns = collections.Counter(
        t["turns"][0] for t in tasks if t["type"] in ("search", "no_answer", "ticket", "boundary")
    )
    dups = [q for q, c in first_turns.items() if c > 1]
    if dups:
        errors.append(f"单轮题重复 {len(dups)} 条: {dups[:3]}")
    # 多轮 pair 不重复
    pairs = collections.Counter((t["turns"][0], t["turns"][1]) for t in tasks if t["type"] == "followup")
    if any(c > 1 for c in pairs.values()):
        errors.append("多轮题有重复 pair")

    docs_text = {}
    if docs_dir and Path(docs_dir).exists():
        for p in Path(docs_dir).glob("*.md"):
            docs_text[p.name] = p.read_text(encoding="utf-8")
    suffix_text = collections.defaultdict(list)
    for doc, text in docs_text.items():
        suffix_text[suffix_of(doc)].append(text)

    for t in tasks:
        typ, exp = t["type"], t["expect"]
        if not t["turns"]:
            errors.append(f"{t['id']} 没有 turns")
        if typ in ("search", "followup"):
            sfx = exp.get("cited_suffix", "")
            if not exp.get("keywords"):
                errors.append(f"{t['id']} 没有 keywords")
            if typ == "search":
                # search 任务：suffix 以 expected_doc 为准（长上下文题的问题开头有场景，不能从句子开头抽实体）
                if sfx != suffix_of(exp.get("expected_doc", "")):
                    errors.append(f"{t['id']} cited_suffix 与 expected_doc 不一致: {sfx} / {exp.get('expected_doc')}")
                if sfx not in set(ent_suffix.values()):
                    errors.append(f"{t['id']} suffix 不对应任何实体: {sfx}")
            else:
                ent = exp.get("entity") or entity_of(t["turns"][0])
                if not ent or ent not in t["turns"][0]:
                    errors.append(f"{t['id']} 第一轮缺实体")
                if ent and ent in t["turns"][1]:
                    errors.append(f"{t['id']} 第二轮没省略实体")
                if sfx != ent_suffix.get(ent, ""):
                    errors.append(f"{t['id']} cited_suffix 与实体不一致: {sfx} / {ent}")
                if exp.get("expected_doc") and not exp["expected_doc"].endswith(sfx):
                    errors.append(f"{t['id']} expected_doc 与 cited_suffix 不匹配")
            for kw in exp.get("keywords", []):
                if docs_text and not any(kw in text for text in suffix_text[sfx]):
                    errors.append(f"{t['id']} 关键词 {kw!r} 不在 {sfx} 的文档里")
        elif typ == "no_answer":
            if exp.get("answerable") is not False or exp.get("keywords") != ["无法回答"]:
                errors.append(f"{t['id']} no_answer expect 不对")
        elif typ == "ticket":
            if exp.get("ticket_created") != exp.get("approval"):
                errors.append(f"{t['id']} ticket_created/approval 不一致")
            if exp.get("ticket_keyword", "") not in t["turns"][0]:
                errors.append(f"{t['id']} ticket_keyword 不在 prompt 里")
        elif typ == "boundary":
            if "create_ticket" not in exp.get("forbidden_tool", []):
                errors.append(f"{t['id']} boundary 没禁止 create_ticket")
            if exp.get("ticket_created") is not False:
                errors.append(f"{t['id']} boundary ticket_created 应为 False")
        else:
            errors.append(f"{t['id']} 未知类型 {typ}")

    # 新题必须是旧题没问过的（首轮）
    old_q = {x["question"] for x in qa}
    for t in tasks:
        if t.get("source") == "meta_new" and t["turns"][0] in old_q:
            errors.append(f"{t['id']} 新题与旧题重复")

    ticket_sub = collections.Counter(t["sub_type"] for t in tasks if t["type"] == "ticket")
    if ticket_sub != {"ticket_approve": 20, "ticket_reject": 20}:
        errors.append(f"工单同意/拒绝数量不对: {dict(ticket_sub)}")
    bd_sub = collections.Counter(t["sub_type"] for t in tasks if t["type"] == "boundary")

    report = {
        "ok": not errors,
        "total": len(tasks),
        "by_type": dict(counts),
        "by_sub_type": dict(collections.Counter(t["sub_type"] for t in tasks)),
        "ticket_sub": dict(ticket_sub),
        "boundary_sub": dict(bd_sub),
        "old_coverage": {"expected": len(old_ids), "included": len(included)},
        "docs_validation": bool(docs_text),
        "errors": errors,
        "error_count": len(errors),
    }
    if validation_out:
        Path(validation_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-qa", default="eval/source/qa_dataset_medium.jsonl")
    ap.add_argument("--source-meta", default="eval/source/docs_meta_medium.jsonl")
    ap.add_argument("--docs-dir", default="")
    ap.add_argument("--out", default="eval/agent_eval_500.jsonl")
    ap.add_argument("--validation-out", default="eval/agent_eval_500_validation.json")
    args = ap.parse_args()

    tasks = build(args)
    qa = [json.loads(l) for l in Path(args.source_qa).read_text(encoding="utf-8").splitlines() if l.strip()]
    meta = [json.loads(l) for l in Path(args.source_meta).read_text(encoding="utf-8").splitlines() if l.strip()]
    report = validate(tasks, qa, meta, args.docs_dir, args.validation_out)
    Path(args.out).write_text(
        "\n".join(json.dumps(t, ensure_ascii=False) for t in tasks) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: report[k] for k in (
        "ok", "total", "by_type", "by_sub_type", "ticket_sub", "boundary_sub",
        "old_coverage", "docs_validation", "error_count", "errors"
    )}, ensure_ascii=False, indent=2))
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
