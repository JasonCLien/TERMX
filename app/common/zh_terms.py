ZH_TO_EN = {
    "交通流": "traffic flow",
    "混合交通流": "mixed traffic flow",
    "车路协同": "vehicle infrastructure cooperation v2i coordination",
    "车联网": "connected vehicle v2x",
    "网联车辆": "connected vehicle",
    "自动驾驶": "automated driving autonomous driving",
    "自动驾驶车辆": "autonomous vehicle automated vehicle",
    "网联自动驾驶汽车": "connected and automated vehicle cav",
    "智能网联汽车": "connected and automated vehicle cav",
    "车辆编队": "vehicle platoon platoon formation",
    "车队": "vehicle platoon",
    "匝道": "on-ramp ramp",
    "合流": "merging",
    "换道": "lane change",
    "车道变换": "lane change",
    "速度控制": "speed control",
    "轨迹规划": "trajectory planning",
    "模型预测控制": "model predictive control",
    "强化学习": "reinforcement learning",
    "交通信号": "traffic signal",
    "交叉口": "intersection",
    "通行能力": "capacity",
    "拥堵": "congestion",
    "安全": "safety",
    "排放": "emission",
    "能耗": "energy consumption fuel consumption",
    "组成队列": "vehicle platooning platoon formation CAV platooning",
    "队列行驶": "vehicle platooning platoon formation cooperative adaptive cruise control",
    "自动组成队列": "automated platoon formation vehicle platooning CAV platooning",
    "高速公路上自动组成队列行驶": "highway vehicle platooning platoon formation automated highway systems",
}

EN_TO_ZH_HINTS = [
    ("traffic flow", "交通流"),
    ("mixed traffic", "混合交通"),
    ("vehicle infrastructure", "车路协同"),
    ("v2i", "车路协同"),
    ("v2x", "车联网"),
    ("connected automated vehicle", "网联自动驾驶汽车"),
    ("cav", "网联自动驾驶汽车"),
    ("autonomous vehicle", "自动驾驶车辆"),
    ("automated vehicle", "自动驾驶车辆"),
    ("platoon formation", "车辆编队"),
    ("platoon", "车辆编队"),
    ("on-ramp", "匝道"),
    ("ramp", "匝道"),
    ("merging", "合流"),
    ("lane change", "换道"),
    ("speed control", "速度控制"),
    ("trajectory", "轨迹"),
    ("model predictive control", "模型预测控制"),
    ("reinforcement learning", "强化学习"),
    ("traffic signal", "交通信号"),
    ("intersection", "交叉口"),
    ("capacity", "通行能力"),
    ("congestion", "拥堵"),
    ("safety", "安全"),
    ("emission", "排放"),
    ("energy", "能耗"),
    ("fuel", "燃油"),
]


def expand_zh_query(query: str) -> str:
    expanded = [query]
    for zh, en in ZH_TO_EN.items():
        if zh in query:
            expanded.append(en)
    return " ".join(expanded)


def zh_hint_for_english(term: str) -> str:
    lower = term.lower()
    hits = []
    for en, zh in EN_TO_ZH_HINTS:
        if en in lower and zh not in hits:
            hits.append(zh)
    return ";".join(hits[:3])
