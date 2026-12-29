"""Title ranking without network calls, topic labels or query-specific lookup tables.

Give the ranker public strings and embeddings in the same order. A support set is
an explicit list of earlier, confirmed items, NOT the current query's answer.
"""

from __future__ import annotations
from collections import defaultdict, Counter
import math
import re
import unicodedata
import numpy as np

# General research vocabulary, shared by sparse and hybrid ranking. No publication names.
CUES = {
    "屏幕": "screen",
    "界面": "interface gui",
    "操作系统": "operating system",
    "浏览器": "browser web",
    "网页": "web",
    "网站": "web",
    "智能体": "agent",
    "多智能体": "multi agent",
    "代理": "agent",
    "动作": "action",
    "定位": "grounding",
    "交互": "interaction",
    "可靠": "reliability",
    "数据集": "dataset",
    "评测": "evaluation benchmark",
    "基准": "benchmark",
    "评估": "evaluation",
    "推理": "reasoning inference",
    "加速": "acceleration efficient",
    "大语言模型": "llm language model",
    "大模型": "llm",
    "对话": "dialogue",
    "键值": "kv",
    "缓存": "cache",
    "显存": "memory",
    "注意力": "attention",
    "压缩": "compression",
    "稀疏": "sparse sparsity",
    "量化": "quantization",
    "投机": "speculative",
    "推测": "speculative",
    "解码": "decoding",
    "草稿": "draft",
    "吞吐": "throughput",
    "延迟": "latency",
    "长上下文": "long context",
    "上下文": "context",
    "视频": "video",
    "语音": "speech",
    "视听": "audio visual",
    "图像": "image",
    "视觉": "visual",
    "语言": "language",
    "模态": "modality",
    "跨模态": "cross modal",
    "多模态": "multimodal",
    "声音": "audio",
    "音频": "audio",
    "分离": "separation",
    "数据": "data",
    "训练": "training",
    "生成": "generation",
    "摘要": "summarization",
    "检索": "retrieval",
    "表征": "representation",
    "嵌入": "embedding",
    "幻觉": "hallucination",
    "检测": "detection",
    "反馈": "feedback",
    "奖励": "reward",
    "验证": "verification",
    "过程": "process",
    "强化学习": "reinforcement learning",
    "监督": "supervised",
    "遗忘": "unlearning",
    "蒸馏": "distillation",
    "建模": "modeling",
    "优化": "optimization",
    "安全": "safety",
    "隐私": "privacy",
    "泛化": "generalization",
    "偏好": "preference",
    "扩散": "diffusion",
    "神经网络": "neural network",
    "实验": "experiment",
    "日志": "log",
    "结果": "result",
    "论文": "paper",
    "笔记": "notes",
    "注意": "attention",
    "分类": "classification",
    "嵌套": "nested",
    "预测": "prediction",
}
NOISE = set(
    "a about am among an and are as at be does during for from have how i in is it me of on or our please some that the their these they this those to using we what which with would".split()
)


def words(s, expand=False):
    s = unicodedata.normalize("NFKC", s).casefold()
    if expand:
        s += " " + " ".join(v for k, v in CUES.items() if k in s)
    out = []
    for w in re.findall(r"[a-z0-9]+|[\u3400-\u9fff]+", s):
        if w in NOISE:
            continue
        if "\u3400" <= w[0] <= "\u9fff":
            out.extend(w[i : i + 2] for i in range(max(1, len(w) - 1)))
        else:
            out.append(
                w[:-1] if w.endswith("s") and len(w) >= 4 and not w.endswith(("ss", "us", "is")) else w
            )
    return out


class Sparse:
    def __init__(self, titles):
        self.n = len(titles)
        self.post = defaultdict(list)
        lengths = np.zeros(self.n)
        for i, title in enumerate(titles):
            c = Counter(words(title))
            lengths[i] = sum(c.values())
            for w, n in c.items():
                self.post[w].append((i, n))
        self.reg = 1.2 * (0.25 + 0.75 * lengths / max(1, lengths.sum() / max(self.n, 1)))

    def score(self, query):
        out = np.zeros(self.n)
        for w in dict.fromkeys(words(query, True)):
            pairs = self.post.get(w)
            if not pairs:
                continue
            weight = math.log((self.n + 1) / (len(pairs) + 0.5))
            for j, c in pairs:
                out[j] += weight * (c * 2.2) / (c + self.reg[j])
        return out


def check(v):
    if not np.isfinite(v).all():
        raise ValueError("Nonfinite vector")
    return v


def ordered(s):
    return np.argsort(-check(s), kind="stable")


def profile(scores, vec, support):
    """Identical shrinkage to the frozen screen benchmark. One vote per confirmed title."""
    if support is None or len(support) == 0:
        return scores
    n = len(support)
    weight = 0.80 * n / (n + 3)
    center = support.mean(0)
    return check((1 - weight) * scores + weight * (vec @ center / max(1e-8, np.linalg.norm(center))))


def blend(bm, dense):
    """Weighted reciprocal rank fusion; a missing term gets zero sparse credit."""
    if len(bm) != len(dense):
        raise ValueError("Misaligned score arrays")
    out = np.zeros(len(dense))
    for s, w, skip in [(bm, 0.46, True), (dense, 0.54, False)]:
        idx = ordered(s)
        if skip:
            idx = idx[s[idx] > 0]
        out[idx] += w / (9 + np.arange(len(idx)))
    return out


def scores(bm, query, vec, support=()):
    if len(bm) != len(vec) or vec.ndim != 2 or vec.shape[1:] != query.shape:
        raise ValueError("Query or embedding mismatch")
    original = check(vec @ query)
    with_memory = profile(original, vec, support)
    return dict(
        bm25=bm,
        semantic=original,
        profile=with_memory,
        hybrid=blend(bm, original),
        personal=blend(bm, with_memory),
    )
