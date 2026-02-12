import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np

from .LLM_wrapper import LLMWrapper


ROOT_DIR = Path(__file__).resolve().parents[1]
SALES_VECTOR_STORE_PATH = Path(__file__).resolve().parent / "vector_store.npz"
MEDICAL_VECTOR_STORE_PATH = Path(__file__).resolve().parent / "vector_store_medical.npz"
SKILLS_DIR = ROOT_DIR / "skills"


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    b_norm = b / (np.linalg.norm(b) + 1e-8)
    return np.dot(a_norm, b_norm)


def load_vector_store(path: Path) -> Tuple[np.ndarray, List[str], List[str]]:
    data = np.load(path, allow_pickle=True)
    embeddings = data["embeddings"].astype("float32")
    texts = data["texts"].tolist()
    vocab = data["vocab"].tolist()
    return embeddings, texts, vocab


def tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


def embed_query(query: str, vocab: List[str]) -> np.ndarray:
    vocab_index = {w: i for i, w in enumerate(vocab)}
    vec = np.zeros(len(vocab), dtype="float32")
    for token in tokenize(query):
        col = vocab_index.get(token)
        if col is not None:
            vec[col] += 1.0
    return vec


def retrieve_contexts(
    embeddings: np.ndarray,
    texts: List[str],
    vocab: List[str],
    query: str,
    top_k: int = 3,
) -> List[str]:
    query_emb = embed_query(query, vocab)
    sims = cosine_similarity(embeddings, query_emb)
    top_idx = np.argsort(-sims)[:top_k]
    return [texts[i] for i in top_idx]


def build_sales_rag_prompt(query: str, contexts: List[str]) -> str:
    context_block = "\n\n---\n\n".join(contexts)
    return (
        "你是一名专业、合规的销售顾问，擅长向普通用户介绍智能家用血压计产品。\n"
        "回答时要口吻自然、真诚，避免夸大效果，不给出具体医疗诊断，只做健康监测建议。\n\n"
        "下面是与你问题相关的销售与产品知识片段（可能不完整，仅供参考）：\n\n"
        f"{context_block}\n\n"
        "请基于这些信息，并结合你的常识，用中文回答用户的问题。"
        "如果知识中没有明确信息，要如实说明“不确定”或“建议咨询医生”，不要编造具体数据或疗效。\n\n"
        f"用户问题：{query}"
    )


def build_medical_rag_prompt(query: str, contexts: List[str]) -> str:
    context_block = "\n\n---\n\n".join(contexts)
    return (
        "你是一名谨慎的健康科普助理，只提供基础健康监测与科普信息，不能进行诊断或给出具体治疗、用药建议。\n\n"
        "下面是与问题相关的医疗与健康监测科普片段（仅供参考）：\n\n"
        f"{context_block}\n\n"
        "请用通俗的中文解释相关概念，并反复提醒：这不构成医疗建议，有具体症状一定要咨询专业医生。\n\n"
        f"用户问题：{query}"
    )


def build_sales_script_prompt(query: str) -> str:
    return (
        "你是一名资深销售培训师，擅长为电话销售和线下面对面沟通设计话术。\n"
        "请根据用户给出的场景或需求，输出 1-2 段可以直接照读的中文销售话术，语气自然真诚，"
        "强调产品价值但不过度夸张，不涉及具体医疗效果承诺。\n\n"
        f"用户的销售场景描述：{query}"
    )


def sales_qa_skill(sales_store: Tuple[np.ndarray, List[str], List[str]], query: str) -> str:
    embeddings, texts, vocab = sales_store
    contexts = retrieve_contexts(embeddings, texts, vocab, query, top_k=3)
    prompt = build_sales_rag_prompt(query, contexts)
    messages = [
        {"role": "system", "content": "你是一个合规的销售与健康监测顾问。"},
        {"role": "user", "content": prompt},
    ]
    _, answer = LLMWrapper.call_gemini(messages, "gemini-2.5-pro")
    return answer


def medical_qa_skill(medical_store: Tuple[np.ndarray, List[str], List[str]], query: str) -> str:
    embeddings, texts, vocab = medical_store
    contexts = retrieve_contexts(embeddings, texts, vocab, query, top_k=3)
    prompt = build_medical_rag_prompt(query, contexts)
    messages = [
        {"role": "system", "content": "你是一个谨慎的健康科普助理，而不是医生。"},
        {"role": "user", "content": prompt},
    ]
    _, answer = LLMWrapper.call_gemini(messages, "gemini-2.5-pro")
    return answer


def sales_script_skill(query: str) -> str:
    prompt = build_sales_script_prompt(query)
    messages = [
        {"role": "system", "content": "你是销售话术设计专家。"},
        {"role": "user", "content": prompt},
    ]
    _, answer = LLMWrapper.call_gemini(messages, "gemini-2.5-pro")
    return answer


@dataclass
class SkillSpec:
    name: str
    description: str
    input_hint: str


def load_skill_specs() -> List[SkillSpec]:
    specs: List[SkillSpec] = []

    if not SKILLS_DIR.exists():
        return specs

    for path in sorted(SKILLS_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            specs.append(
                SkillSpec(
                    name=data["name"],
                    description=data.get("description", ""),
                    input_hint=data.get("input_hint", ""),
                )
            )
        except Exception:
            continue

    return specs


SKILLS: List[SkillSpec] = load_skill_specs()


def build_router_prompt(question: str) -> str:
    skills_block_lines = []
    for s in SKILLS:
        skills_block_lines.append(
            f"- name: {s.name}\n  description: {s.description}\n  input_hint: {s.input_hint}"
        )
    skills_block = "\n".join(skills_block_lines)

    return (
        "你是一个 Skill 路由器，负责为用户的问题选择最合适的一个 Skill。\n"
        "下面是当前可用的 Skill 列表（每个 Skill 只能是 name 中列出的值之一）：\n\n"
        f"{skills_block}\n\n"
        "请根据用户问题，选择最合适的一个 Skill，并只输出一个 JSON 对象，不要输出其他文字。\n"
        "禁止使用 Markdown 代码块包裹 JSON。\n"
        "JSON 格式如下：\n"
        '{ "skill": "<skill_name>", "reason": "<简要中文理由>" }\n\n'
        "用户问题：\n"
        f"{question}"
    )


def heuristic_route_by_keywords(question: str) -> Dict[str, str]:
    q = question.lower()

    script_keywords = ["话术", "开场白", "异议", "跟进", "电销", "销售脚本"]
    medical_keywords = ["高血压", "就医", "症状", "诊断", "舒张压", "收缩压", "血压值", "医生"]

    if any(k in q for k in script_keywords):
        return {"skill": "sales_script", "reason": "关键词兜底命中：销售话术类问题。"}
    if any(k in q for k in medical_keywords):
        return {"skill": "medical_qa", "reason": "关键词兜底命中：医疗科普类问题。"}
    return {"skill": "sales_qa", "reason": "关键词兜底未命中，默认销售问答。"}


def parse_router_output(content: str, question: str) -> Dict[str, str]:
    raw = (content or "").strip()
    if not raw:
        return {"skill": "sales_qa", "reason": "路由模型返回为空，使用默认销售问答 Skill。"}

    try:
        data = json.loads(raw)
        if isinstance(data, dict) and "skill" in data:
            return data
    except Exception:
        pass

    match = re.search(r"\{[\s\S]*?\}", raw)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict) and "skill" in data:
                return data
        except Exception:
            pass

    fallback = heuristic_route_by_keywords(question)
    fallback["reason"] = f"解析失败，{fallback['reason']}"
    return fallback


def route_skill(question: str) -> Dict[str, str]:
    prompt = build_router_prompt(question)
    messages = [
        {"role": "system", "content": "你是一个严格按要求输出 JSON 的 Skill 路由器。"},
        {"role": "user", "content": prompt},
    ]
    _, content = LLMWrapper.call_gemini(messages, "gemini-2.5-pro")
    print(f"[路由原始输出] {content}")
    return parse_router_output(content, question)


def chat_router_loop() -> None:
    if not SALES_VECTOR_STORE_PATH.exists():
        raise FileNotFoundError(
            f"销售向量库未找到：{SALES_VECTOR_STORE_PATH}，请先运行 `python -m rag_demo.ingest`。"
        )
    if not MEDICAL_VECTOR_STORE_PATH.exists():
        raise FileNotFoundError(
            f"医疗向量库未找到：{MEDICAL_VECTOR_STORE_PATH}，请先运行 `python -m rag_demo.ingest_medical`。"
        )

    sales_store = load_vector_store(SALES_VECTOR_STORE_PATH)
    medical_store = load_vector_store(MEDICAL_VECTOR_STORE_PATH)

    skill_funcs: Dict[str, Callable[[str], str]] = {
        "sales_qa": lambda q: sales_qa_skill(sales_store, q),
        "medical_qa": lambda q: medical_qa_skill(medical_store, q),
        "sales_script": lambda q: sales_script_skill(q),
    }

    print("多 Skill RAG+LLM Demo")
    print("当前可用 Skill：", ", ".join(s.name for s in SKILLS))
    print("你可以随便提问，模型会自动选择 Skill。输入 exit / quit 退出。")

    while True:
        try:
            question = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if question.lower() in {"exit", "quit"}:
            print("再见！")
            break

        if not question:
            continue

        route_info = route_skill(question)
        skill_name = route_info.get("skill", "sales_qa")
        reason = route_info.get("reason", "")

        print(f"\n[路由器选择的 Skill] {skill_name}")
        if reason:
            print(f"[路由理由] {reason}")

        func = skill_funcs.get(skill_name, skill_funcs["sales_qa"])

        try:
            answer = func(question)
            print(f"\n助手：{answer}\n")
        except Exception as e:
            print(f"[执行 Skill 时出错] {e}")


if __name__ == "__main__":
    chat_router_loop()

