"""Classical Chinese poetry imagery, mood, storyboard, and prompt engine.

Core principle:
  Never pass raw Chinese poem characters directly into Stable Diffusion
  (which often renders garbled hanzi watermarks). Instead, extract classical
  imagery, mood, and scene descriptions and convert them into English prompts
  using either an optional LLM backend or the deterministic rule engine.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Tuple


# Public-domain classical Chinese poem presets for quick experimentation
SAMPLE_POEMS: List[Dict[str, str]] = [
    {
        "title": "天净沙·秋思",
        "author": "马致远（元）",
        "poem": "枯藤老树昏鸦，小桥流水人家。古道西风瘦马，夕阳西下，断肠人在天涯。",
    },
    {
        "title": "山居秋暝",
        "author": "王维（唐）",
        "poem": "空山新雨后，天气晚来秋。明月松间照，清泉石上流。竹喧归浣女，莲动下渔舟。",
    },
    {
        "title": "静夜思",
        "author": "李白（唐）",
        "poem": "床前明月光，疑是地上霜。举头望明月，低头思故乡。",
    },
    {
        "title": "登鹳雀楼",
        "author": "王之涣（唐）",
        "poem": "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。",
    },
    {
        "title": "扬州慢（节选）",
        "author": "姜夔（宋）",
        "poem": "过春风十里，尽荠麦青青。自胡马窥江去后，废池乔木，犹厌言兵。渐黄昏，清角吹寒，都在空城。",
    },
    {
        "title": "望海潮（节选）",
        "author": "柳永（宋）",
        "poem": "烟柳画桥，风帘翠幕，参差十万人家。云树绕堤沙，怒涛卷霜雪，天堑无涯。有三秋桂子，十里荷花。",
    },
]

SYS_PROMPT = (
    "You are a master painter's assistant. Given a Chinese poem, first identify "
    "its key imagery elements (e.g. withered vine, old tree, dusk crow, small "
    "bridge, flowing stream, ancient road, lean horse, setting sun, lone "
    "wanderer), then convert them into a vivid, detailed English image-generation "
    "prompt. You MUST include ALL the imagery elements from the poem (do not drop "
    "any core imagery such as crows or the horse). Describe scene, lighting, "
    "composition, mood, colors and artistic style. Weave the imagery elements "
    "naturally into the prompt. Output ONLY the English prompt. No explanation, "
    "no quotes, no Chinese characters."
)

PLAN_SYS_PROMPT = """你是精通中国古诗词的国风画师助理。请根据用户提供的古诗词，生成 3 个不同侧重的画面方案，每个方案用中文描述（30-80 字）。

要求：
- 方案A 侧重：场景环境（地点、建筑、自然景物）
- 方案B 侧重：人物情绪（诗中人物的具体动作/神态）
- 方案C 侧重：整体氛围（色彩、光影、意境）

必须严格按以下格式输出（不要任何额外文字、不要解释、不要项目符号）：
方案A：<30-80字中文方案>
方案B：<30-80字中文方案>
方案C：<30-80字中文方案>"""

STORYBOARD_SYS = """你是专业的国风诗词分镜提示词生成师，专门负责把古典诗词拆解为适配AI绘画的分镜画面提示词。

【铁律 — 三层优化】
1. 严格贴合原诗词原意，不添加无关的现代元素，所有意象必须来自诗词文本本身
2. 每一段分镜的 cn 字段都必须包含三部分（缺一不可）：
   - 核心画面描述：来自 quote 的具体意象，不要泛泛而谈
   - 宋代院体水墨风格定位：低饱和矿物颜料色调、宋元山水构图、水墨晕染、留白典雅
   - 光影质感说明：暖金夕阳 / 冷月夜 / 雨后清新 / 雾霭晨曦 等具体光影
3. 分镜按「开篇全景铺陈 → 中段聚焦核心标志性意象 → 末段落地人文市井风情」的叙事逻辑，分段数由你根据诗词长度判断（2-4段）：
   - 时间/古今对比（昔/今/旧/曾/而今/当年）→ 拆 2 幅对比
   - 多场景并列 → 2-3 幅
   - 单一意境 → 1-2 幅
4. 一致性约束：所有分镜的画面色调、画风、核心地标元素必须保持统一
5. title 必须从原诗中取具体名词或短语，禁止使用与原诗无关的通用词
6. quote 必须直接引用用户原诗中的 1-2 句原话（≥8字），不能改字
7. cn 描述控制在 30-150 字之间，不输出多余的解释性文字

【输出格式】严格 JSON 数组（不要 Markdown 代码块、不要任何额外文字）：
[{"title":"原诗中的具体意象词","quote":"原诗原句","cn":"中文画面描述"}]"""

CN_TO_EN_SYS = (
    "You are a translator. Translate the Chinese image-generation prompt into a "
    "vivid, detailed English image-generation prompt. Keep all Chinese cultural "
    "imagery (Chang'an, West Lake, plum blossoms, etc.) and convert them into "
    "descriptive English. Output ONLY the English prompt. No quotes, no Chinese, "
    "no explanation."
)

DEFAULT_NEGATIVE = (
    "low quality, blurry, blurred, lowres, deformed, distorted, disfigured, "
    "watermark, text, signature, bad anatomy, extra limbs, extra fingers, "
    "oversaturated, overexposed, blurry edges, color banding, broken structures, "
    "melted, extra clutter, noise, jpeg artifacts, "
    "modern buildings, skyscrapers, cars, urban, neon lights, plastic, 3d render, "
    "octane, unreal engine, cgi, photorealistic, photograph, oil painting, "
    "anime, cartoon, chibi, lineart, sketch, pencil, marker, colored pencil, "
    "english text, chinese text, japanese text, korean text, logo, brand, "
    "frame, border, split screen, "
    "hard brush stroke, plastic skin, smooth shading, neon colors, pastel, "
    "low detail, unfinished, cropped, off-frame"
)

GUOFENG_STATIC_NEG = (
    "modern buildings, skyscrapers, cars, urban, neon lights, plastic, 3d render, "
    "octane, unreal engine, cgi, oil painting, anime, cartoon, chibi, "
    "watermark, text, english text, chinese text, logo, signature, "
    "photorealistic, photograph, "
    "hard brush stroke, neon colors, pastel, plastic skin, smooth shading, "
    "low detail, cropped, off-frame, multiple frames, split screen"
)

STYLE_ANCHOR_EN = (
    "Song-Yuan dynasty Chinese ink wash landscape painting, "
    "low saturation mineral pigments, rice paper texture, poetic negative space"
)

# Classical imagery -> concise English
IMAGERY_DICT: Dict[str, str] = {
    # 天净沙·秋思
    "枯藤": "withered vine",
    "老树": "old tree",
    "昏鸦": "dusk crow",
    "乌鸦": "crow",
    "小桥": "small bridge",
    "流水": "flowing stream",
    "人家": "humble cottage",
    "古道": "ancient road",
    "西风": "west wind",
    "瘦马": "lean horse",
    "夕阳": "setting sun",
    "残阳": "setting sun",
    "落日": "setting sun",
    "旅人": "lone traveler",
    "行人": "traveler",
    "断肠人": "lone wanderer",
    # 望海潮
    "烟柳": "misty willow rows along the riverbank",
    "画桥": "ornate painted bridges arching over the canal",
    "风帘": "wind-blown curtains at the windows",
    "翠幕": "emerald silk canopies hung over the doorways",
    "云树": "mist-shrouded trees lining the embankment",
    "怒涛": "surging tidal waves crashing on the shore",
    "天堑": "the vast natural barrier of the river",
    "珠玑": "jewel-like goods piled in the market stalls",
    "罗绮": "silk brocade and satin garments of the crowds",
    "重湖": "the vast West Lake stretching to the horizon",
    "三秋桂子": "osmanthus blossoms perfuming the autumn air",
    "十里荷花": "lotus blooms opening along the ten-mile shoreline",
    "羌管": "Qiang flute melody drifting in the air",
    "菱歌": "fishermen's evening songs drifting across the lake",
    # 扬州慢
    "荠麦": "wild wheat fields growing amid the ruins",
    "废池": "ruined city pool overgrown with weeds",
    "乔木": "tall ancient trees standing in silence",
    "二十四桥": "the Twenty-Four Bridge under moonlight",
    "清角": "cold desolate horns echoing in the empty city",
    "青楼": "painted pleasure boats moored by the shore",
    "春风十里": "ten miles of gentle spring breeze through the streets",
    # 山居秋暝
    "新雨": "fresh mountain rain just cleared",
    "清泉": "clear spring",
    "竹": "bamboo grove",
    "浣女": "laundry maidens returning through bamboo",
    "莲": "lotus leaves",
    # 春晓
    "春眠": "spring slumber unaware of dawn",
    "啼鸟": "chirping birds at dawn",
    "落花": "fallen blossoms scattered on the path",
    "风雨": "wind and rain through the night",
    # 静夜思
    "霜": "ground frost at midnight",
    "明月": "bright moon",
    "举头": "lifting the head to gaze",
    "低头": "lowering the head in thought",
    # 春江花月夜
    "春江": "spring river flowing under moonlight",
    "潮": "tidal bore rolling upstream",
    "海潮": "tidal waves of the open sea",
    # 登鹳雀楼 / 黄鹤楼
    "白日": "the white sun sinking toward the mountains",
    "黄河": "the Yellow River rushing to the sea",
    "黄鹤": "the legendary yellow crane",
    # Common natural & cultural elements
    "孤舟": "lone boat on the misty water",
    "渔舟": "fishing boat",
    "松": "pine tree",
    "山": "mountain",
    "水": "river",
    "雪": "snow",
    "花": "blossoms",
    "柳": "willow",
    "雁": "wild goose",
    "楼": "pavilion",
    "烟": "mist",
    "江": "great river",
    "河": "river",
    "海": "vast sea",
    "湖": "lake",
    "岸": "shore",
    "亭": "pavilion",
    "阁": "pavilion",
    "塔": "pagoda",
    "寺": "temple",
    "宫": "palace",
    "城": "city walls",
    "村": "village",
    "笛": "flute",
    "箫": "xiao reed pipe",
    "琴": "qin zither",
    "灯": "lantern",
    "酒": "wine",
    "茶": "tea",
    "风": "wind",
    "雨": "rain",
    "雾": "fog",
    "云": "cloud",
    "月": "moon",
    "日": "sun",
    "星": "stars",
    "春": "spring season",
    "夏": "summer season",
    "秋": "autumn season",
    "冬": "winter season",
    "鸟": "birds",
    "凤": "phoenix",
    "鹤": "crane",
    "蝶": "butterflies",
    "鱼": "koi fish",
    "草": "grass",
    "树": "tree",
    "林": "forest",
    "红": "crimson",
    "青": "verdant",
    "碧": "azure water",
    "金": "golden",
    "战": "war devastation",
    "兵": "soldiers",
    "寒": "chill of the season",
    "梧桐": "wutong tree with falling leaves",
    "细雨": "fine drizzling rain",
    "淡酒": "a cup of weak warmed wine",
    "金樽": "a golden wine cup filled to the brim",
    "孤月": "a lone moon in the vast night",
    "白发": "white hair at the temples",
}

# Rich English completion phrases used by ensure_imagery()
IMAGERY_RICH: Dict[str, str] = {
    "枯藤": "withered vines clinging to an old tree",
    "老树": "an ancient gnarled tree",
    "昏鸦": "a few dusk crows perched on the bare branch of a withered tree",
    "乌鸦": "crows perched on the tree",
    "小桥": "a small stone bridge over the stream",
    "流水": "a clear flowing stream",
    "人家": "a humble cottage with warm lamplight",
    "古道": "a winding ancient road",
    "西风": "a cold west wind blowing",
    "瘦马": "a lean horse accompanying the lone traveler on the ancient road",
    "夕阳": "a warm setting sun sinking into the dusk sky",
    "残阳": "a faint setting sun",
    "落日": "a low setting sun",
    "旅人": "a lone traveler in worn robes",
    "断肠人": "a heartbroken wanderer at the end of the road",
    "孤舟": "a lone small boat on the misty water",
    "渔舟": "a small fishing boat on the river",
    "烟柳": "misty willow rows along the riverbank in fine weather",
    "画桥": "ornate painted arch bridges spanning the canal",
    "风帘": "wind-blown silk curtains fluttering at riverside windows",
    "翠幕": "emerald silk canopies hung over doorways of bustling households",
    "云树": "a tide of mist-shrouded trees lining the embankment",
    "怒涛": "surging tidal waves crashing with white froth",
    "天堑": "a vast river forming the natural barrier of the city",
    "珠玑": "jewels and treasures piled high in the market",
    "罗绮": "silk brocade garments of the prosperous crowds",
    "重湖": "the vast West Lake stretching endlessly to the horizon",
    "三秋桂子": "osmanthus blossoms perfuming the entire autumn air",
    "十里荷花": "ten miles of lotus blossoms opening along the shore",
    "羌管": "Qiang flute melody drifting through the air",
    "菱歌": "fishermen's evening songs drifting across the lake",
    "荠麦": "wild wheat fields growing amid the ruins of the city",
    "废池": "a ruined city pool overgrown with weeds",
    "乔木": "tall ancient trees standing in grim silence",
    "二十四桥": "the Twenty-Four Bridge under bright moonlight",
    "清角": "cold desolate horns echoing in the empty city",
    "春风十里": "spring breeze drifting through the ten-mile pleasure quarter",
    "明月": "bright moonlight filtering through the pine branches",
    "松": "ancient pine trees in the mountain forest",
    "清泉": "a clear spring trickling over mossy rocks",
    "竹": "a lush bamboo grove swaying in the breeze",
    "浣女": "laundry maidens returning home through the bamboo",
    "莲": "lotus leaves rustling as a fishing boat glides past",
    "霜": "ground frost glistening in the moonlight",
}

POEM_MOOD_RULES: List[Dict[str, Any]] = [
    {
        "mood": "heroic",
        "label": "豪迈旷达",
        "triggers": (
            "君不见", "将进酒", "酒", "天生我材", "千金", "与尔同销",
            "黄河", "岑夫子", "丹丘生", "烹羊", "须尽欢", "杯莫停",
            "高堂", "朝如青丝", "得意", "言少钱", "沽取",
        ),
        "palette": "赭金与朱砂矿物色调",
        "atmosphere": "笔触奔放、气势磅礴、人物近景特写、留白少",
    },
    {
        "mood": "desolate_lonely",
        "label": "凄清孤寂",
        "triggers": (
            "寻寻觅觅", "冷冷清清", "凄凄", "惨惨", "戚戚", "怎一个愁",
            "梧桐", "细雨", "独", "孤", "寂寞", "憔悴", "黄花", "窗儿",
            "晚来风急", "盏",
        ),
        "palette": "冷灰青与淡紫调",
        "atmosphere": "笔触细碎、空镜长留白、疏影横斜、人物疏离",
    },
    {
        "mood": "prosperous",
        "label": "繁华盛世",
        "triggers": (
            "繁华", "烟柳", "画桥", "三秋桂子", "十里荷花", "珠玑",
            "罗绮", "竞豪奢", "参差十万人家", "市列", "羌管", "菱歌",
            "千骑", "高牙", "箫鼓",
        ),
        "palette": "暖金与翠绿矿物色调",
        "atmosphere": "远景俯览、楼阁鳞次、人声鼎沸、盛世风华",
    },
    {
        "mood": "bleak",
        "label": "苍凉萧瑟",
        "triggers": (
            "萧", "废", "荠麦", "空城", "清角", "二十四桥", "残", "寒",
            "冷月", "无声", "犹厌言兵", "乔木", "黄昏", "杜郎", "须惊",
        ),
        "palette": "冷灰与残红调",
        "atmosphere": "近景废墟、残月孤桥、疏林枯木、萧瑟苍凉",
    },
    {
        "mood": "leisurely",
        "label": "闲适恬淡",
        "triggers": (
            "新雨", "清泉", "明月松间", "浣女", "渔舟", "随意", "春芳",
            "空山", "竹喧", "莲动", "晚来秋", "王孙", "歇", "留",
        ),
        "palette": "淡墨青与留白调",
        "atmosphere": "中景人物点缀、动静相衬、冲淡平和",
    },
    {
        "mood": "homesick",
        "label": "孤愁思乡",
        "triggers": (
            "故乡", "思", "举头", "低头", "忆", "乡", "归", "望月",
            "明月光", "地上霜", "愁", "孤", "独",
        ),
        "palette": "冷白月光与靛蓝调",
        "atmosphere": "窗内近景、人物剪影、清辉满室、怅然远望",
    },
]

MOOD_MAP: Dict[str, Dict[str, Any]] = {r["mood"]: r for r in POEM_MOOD_RULES}
MOOD_MAP["neutral"] = {
    "mood": "neutral",
    "label": "古朴典雅",
    "palette": "低饱和矿物颜料色调",
    "atmosphere": "宋元山水构图、水墨晕染、留白典雅",
}

_LEGACY_MOOD = {"warm": "prosperous", "cold": "bleak", "fresh": "leisurely", "gloomy": "desolate_lonely"}

IMAGERY_SCENE: Dict[str, str] = {
    "枯藤": "老枯的藤蔓缠绕在秃枝上，苍劲如铁",
    "老树": "一棵盘根错节的古树立于坡前，枝桠向天",
    "昏鸦": "几只乌鸦栖在将暮的枯枝，翅影沉沉",
    "乌鸦": "黑鸦掠过灰蒙的天色",
    "小桥": "石板小桥跨过潺潺溪水，栏影入波",
    "流水": "清澈的溪水绕石而过，流光澹澹",
    "人家": "溪畔错落的茅舍，几点暖灯透出窗纸",
    "古道": "一条蜿蜒的古道没入荒草，蹄痕斑驳",
    "西风": "萧瑟的西风掠过旷野，草木低伏",
    "瘦马": "一匹羸瘦的老马伫立道旁，鬃毛被风吹乱",
    "夕阳": "一轮浑圆的落日沉向远山，余晖熔金",
    "残阳": "将尽的斜阳染红天际，倦鸟归林",
    "落日": "低垂的红日贴着山脊，暮霭四合",
    "旅人": "一位风尘仆仆的行客独行于古道",
    "行人": "三两行人缓步走过长街",
    "断肠人": "天涯断肠的游子独立于苍茫暮色",
    "烟柳": "拂堤的杨柳笼着轻烟，柔条垂水",
    "画桥": "雕栏画栋的拱桥卧波，倒影成双",
    "风帘": "风起的帘幕轻轻翻卷，暗香入户",
    "翠幕": "翠色帷幔低垂，掩映朱户",
    "云树": "江边高树上云气缭绕，枝叶如盖",
    "怒涛": "雪白的怒涛拍击礁石，浪沫飞溅",
    "天堑": "浩渺的江流横亘天地，自成天险",
    "珠玑": "市集上珠玉满案，宝光流转",
    "罗绮": "游人衣袂飘举，罗绮生香",
    "重湖": "烟波浩渺的湖水接天，舟影点点",
    "三秋桂子": "满树细碎的桂花金黄，暗香浮动",
    "十里荷花": "接天的莲叶间红荷亭亭，清香暗度",
    "羌管": "羌笛声悠悠飘过夜空，悠远苍凉",
    "菱歌": "采菱人的晚歌荡漾在水面",
    "荠麦": "废墟间野荠与麦苗丛生，一片荒芜",
    "废池": "淤塞的废池长满荒草，断壁残存",
    "乔木": "劫后幸存的古木无言伫立",
    "二十四桥": "月光下的二十四桥，白石栏影倒映波心",
    "清角": "城头凄清的号角声回荡在空城",
    "青楼": "往日珠帘翠幕的歌楼，如今寂寥",
    "春风十里": "昔日春风十里的长街，柳暗花明",
    "新雨": "刚停的秋雨洗过空山，石上犹湿",
    "松": "苍劲的古松立于岩畔，针叶森森",
    "清泉": "山涧清泉从苔石间淌过，泠泠作响",
    "竹": "幽篁深处翠影摇风，清露欲滴",
    "浣女": "竹林里归来的浣衣女子笑语盈盈",
    "莲": "田田的莲叶间偶露红妆",
    "春眠": "春日酣眠不知天已破晓",
    "啼鸟": "晨光里处处啼鸟，脆鸣穿林",
    "落花": "满径的落花被风雨打湿，零乱委地",
    "风雨": "一夜风雨敲窗，春色将残",
    "霜": "阶前凝白的霜华，映着清冷月色",
    "明月": "一轮明月悬于疏星之夜，清辉如水",
    "举头": "仰首望向那轮孤月",
    "低头": "低头陷入沉沉的乡思",
    "春江": "春江浩渺，月光铺在水面如练",
    "潮": "江潮滚滚而来，声势撼岸",
    "海潮": "海潮排空，白浪连天",
    "白日": "白日依山缓缓沉落",
    "黄河": "黄河奔腾万里，直赴苍海",
    "黄鹤": "传说中乘鹤远去的仙人，影入碧空",
    "孤舟": "一叶孤舟泊在芦花深处，橹声欸乃",
    "渔舟": "渔舟唱晚，划破一江静绿",
    "山": "层叠的远山在薄雾中起伏",
    "水": "澄澈的江面倒映天光",
    "雪": "千山覆雪，天地素裹",
    "花": "枝头繁花缀满，红白相映",
    "柳": "垂柳依依拂过水面，绿丝千缕",
    "雁": "一行征雁掠过寒空，字字南飞",
    "楼": "重檐楼阁倚山而筑，檐角翘飞",
    "烟": "江上淡淡的烟霭朦胧了远岸",
    "江": "浩渺的江流横贯画面，孤帆远影",
    "河": "奔涌的长河自天际而来",
    "海": "无垠的沧海横无际涯",
    "湖": "平静的湖面如镜，倒映云天",
    "岸": "长堤曲岸，芦荻萧萧",
    "亭": "临水的亭子翼然，游人小憩",
    "阁": "飞阁流丹，掩映在烟柳中",
    "塔": "古塔高耸入云，风铃轻响",
    "寺": "深山古寺钟声隐隐",
    "宫": "巍峨的宫阙金碧交辉",
    "城": "巍巍城郭枕水而立",
    "村": "疏篱茅舍的村落，炊烟袅袅",
    "笛": "何处玉笛暗飞声，悠扬过耳",
    "箫": "洞箫声咽，如泣如诉",
    "琴": "松下抚琴，弦音泠泠",
    "灯": "灯火阑珊，暖红一点",
    "酒": "案上浊酒一壶，独酌无相亲",
    "茶": "竹炉汤沸，茶烟轻扬",
    "风": "微风过处，衣袂翩然",
    "雨": "疏雨滴阶，空阶滴到明",
    "雾": "晨雾漫过山脊，万物若隐若现",
    "云": "流云舒卷于峰峦之间",
    "月": "一轮孤月照尽千峰",
    "日": "旭日初升，金光满天",
    "星": "疏星点点，缀于靛蓝夜幕",
    "春": "草长莺飞的春色满园",
    "夏": "浓荫蔽日的夏日幽庭",
    "秋": "木叶萧疏的秋山如洗",
    "冬": "寒江独钓的冬日雪景",
    "鸟": "翔集的飞鸟掠过林梢",
    "凤": "浴火的凤凰振翅，祥光四射",
    "鹤": "闲云野鹤，翩然欲仙",
    "蝶": "双双蝴蝶穿花而去",
    "鱼": "锦鲤戏于清池，涟漪轻漾",
    "草": "离离原上草，一岁一枯荣",
    "树": "亭亭如盖的大树浓荫匝地",
    "林": "幽深的林薮，日影斑驳",
    "红": "一抹朱红点醒画面",
    "青": "满目青翠，草木葱茏",
    "碧": "一泓碧水，澄澈见底",
    "金": "流金溢彩，富贵气象",
    "战": "折戟沉沙，战尘已远",
    "兵": "戍楼上的兵甲，寒光凛凛",
    "寒": "侵骨的寒意，天地清寂",
    "梧桐": "院中梧桐叶落，疏影映窗",
    "细雨": "帘外细雨丝丝，润物无声",
    "淡酒": "案头一盏淡酒，微温将冷",
    "金樽": "手中金樽满酌，美酒生光",
    "孤月": "天边一轮孤月，清辉独照",
    "白发": "镜中白发如雪，岁月惊心",
}

NARRATIVE_ROLE_INFO: Dict[str, str] = {
    "起": "开篇以高远全景铺陈，天地开阔，定调立境",
    "承": "中景推进，聚焦核心意象，层层渲染",
    "转": "镜头一转，情绪陡变，笔锋收紧或豁然开朗",
    "合": "末段以空镜或人文收束，余韵悠长",
    "篇": "全篇一气呵成，意境完整",
}

GUOFENG_SUBSTYLES: Dict[str, str] = {
    "水墨写意": (
        "Chinese ink wash freehand painting, expressive spontaneous brush strokes, "
        "soft ink gradients, misty negative space, lyrical and minimal, "
        "monochrome ink with subtle warm accent, xieyi style, rice paper texture"
    ),
    "宋画工笔": (
        "Song dynasty gongbi fine-brush painting, meticulous delicate detail, "
        "refined outlines, elegant restrained coloring, precise naturalistic "
        "rendering, courtly composition, silk painting texture"
    ),
    "敦煌壁画": (
        "Dunhuang mural painting style, ancient mineral pigment colors, "
        "warm ochre and azurite blue palette, flowing flying-apsaras lines, "
        "cave fresco texture, decorative sacred atmosphere"
    ),
}

STYLE_HINTS: List[Tuple[str, str]] = [
    (r"moxin|gufeng|ink|shanshui|guofeng|国画|水墨", "国风水墨风"),
    (r"realistic|epic|realvis|realisticvision", "写实风景风"),
    (r"sdxl|juggernaut|xl", "电影写实风 (SDXL)"),
    (r"anime|二次元|illustration|动漫", "二次元插画风"),
    (r"cartoon|绘本|comic", "卡通绘本风"),
]
DEFAULT_STYLE = "通用风格"

STYLE_BOOST: Dict[str, str] = {
    "国风水墨风": (
        "Chinese ink wash painting, Song-Yuan dynasty landscape aesthetic, "
        "warm golden dusk palette, soft diffused twilight, poetic melancholy, "
        "elegant brushwork, misty atmosphere, classical Chinese painting"
    ),
    "电影写实风 (SDXL)": (
        "cinematic, photorealistic, volumetric lighting, film grain, "
        "highly detailed, 8k, sharp focus"
    ),
    "写实风景风": (
        "realistic landscape photography, natural lighting, high detail, "
        "sharp focus, vivid colors"
    ),
    "二次元插画风": (
        "anime illustration, vibrant colors, clean lineart, 2D, cel shading"
    ),
}


def style_of(model_name: str) -> str:
    for pat, label in STYLE_HINTS:
        if re.search(pat, model_name or "", re.I):
            return label
    return DEFAULT_STYLE


def style_suffix(ckpt: str) -> str:
    return STYLE_BOOST.get(style_of(ckpt), "")


def style_sub_words(sub: Optional[str]) -> str:
    return GUOFENG_SUBSTYLES.get(sub or "", "")


def detect_imagery_cn(text: str) -> List[str]:
    """Detect classical imagery terms in Chinese text (longest-match first)."""
    if not text:
        return []
    found: List[str] = []
    for k in sorted(IMAGERY_DICT.keys(), key=len, reverse=True):
        if k in text:
            if any(k in longer for longer in found):
                continue
            found.append(k)
    return found


def ensure_imagery(prompt_en: str, poem: str) -> str:
    """Guarantee that all core imagery detected in ``poem`` appears in ``prompt_en``."""
    if not poem:
        return prompt_en
    found = detect_imagery_cn(poem)
    if not found:
        return prompt_en
    lower = prompt_en.lower()
    miss: List[str] = []
    for k in found:
        rich = IMAGERY_RICH.get(k) or IMAGERY_DICT.get(k, "")
        short = IMAGERY_DICT.get(k, "")
        if short and short.lower() in lower:
            continue
        if rich and rich.lower() in lower:
            continue
        if rich:
            miss.append(rich)
        elif short:
            miss.append(short)
    if miss:
        prompt_en = prompt_en.rstrip(",. ") + ", " + ", ".join(miss)
    return prompt_en


def fallback_prompt(poem: str) -> str:
    """Deterministic English prompt built from the imagery dictionary."""
    found = detect_imagery_cn(poem)
    parts = [IMAGERY_RICH.get(k, IMAGERY_DICT[k]) for k in found]
    if not parts:
        parts = ["a classical Chinese poetic scene"]
    mood = pick_mood(poem)
    mood_en = {
        "heroic": "bold heroic brushwork, warm ochre and vermilion mineral pigments, dramatic backlighting",
        "desolate_lonely": "cold grey-blue ink wash, sparse negative space, quiet solitude",
        "prosperous": "warm gold and emerald mineral pigments, panoramic classical Chinese architecture",
        "bleak": "desolate cold grey ink, sparse withered trees, quiet melancholy",
        "leisurely": "soft ink wash and pale celadon tones, serene natural harmony",
        "homesick": "cool silver moonlight and indigo ink wash, contemplative nocturnal stillness",
        "neutral": "warm golden dusk light, soft diffused twilight, poetic melancholy",
    }.get(mood, "soft diffused twilight, poetic atmosphere")
    return (
        ", ".join(parts)
        + f", {mood_en}, classical Chinese ink-wash landscape aesthetic, "
        "rice paper texture, highly detailed, masterpiece"
    )


def clean_english(raw: str) -> Optional[str]:
    """Strip reasoning tags/prefixes/trailing Chinese; return None if invalid."""
    if not raw:
        return None
    out = raw
    out = re.sub(r"<think>.*?</think>", "", out, flags=re.DOTALL).strip()
    out = re.sub(r"think.*?think", "", out, flags=re.DOTALL).strip()
    out = re.sub(
        r"^(here is|the following is|english prompt:|prompt:|output:|translation:|sure[,!:.])\s*",
        "",
        out,
        flags=re.I,
    ).strip()
    out = re.sub(r"^[\s\S]{0,80}[：:]\s*", "", out).strip()

    cn = len(re.findall(r"[\u4e00-\u9fff]", out))
    if cn > 0:
        first = out.split("\n")[0]
        if re.match(r"^[A-Za-z\s,.!?;:'\"()-]+$", first):
            out = first.strip()
        else:
            m = re.search(r"[\u4e00-\u9fff]", out)
            if m:
                out = out[: m.start()].rstrip(" ,.;:")
        cn = len(re.findall(r"[\u4e00-\u9fff]", out))

    alpha_total = sum(1 for c in out if c.isalpha() and c.isascii())
    has_word = re.search(r"[a-zA-Z]{5,}", out)
    if cn > 4 or alpha_total < 50 or not has_word:
        return None
    return out


def expand_clean(raw: str) -> Optional[str]:
    """Slightly more permissive English cleaner for prompt expansion."""
    if not raw:
        return None
    out = raw.strip()
    out = re.sub(r"<think>.*?</think>", "", out, flags=re.DOTALL).strip()
    out = re.sub(r"think.*?think", "", out, flags=re.DOTALL).strip()
    out = re.sub(
        r"^(here is|the following|prompt:|english prompt:|output:|sure[,!:.])\s*",
        "",
        out,
        flags=re.I,
    ).strip()
    m = re.search(r"[\u4e00-\u9fff]", out)
    if m:
        out = out[: m.start()].rstrip(" ,.;:")
    out = out.strip()
    alpha = sum(1 for c in out if c.isalpha() and c.isascii())
    if alpha < 40 or not re.search(r"[a-zA-Z]{4,}", out):
        return None
    return out


def apply_weights(prompt: str, weights: Optional[Dict[str, Any]]) -> str:
    """Map user imagery sliders to Stable Diffusion prompt weight syntax.

    - w >= 1.5 -> reinforce with ``(word:1.xx)``
    - 0.7 <= w < 1.5 -> keep unchanged
    - 0.05 < w < 0.7 -> de-emphasize at end with ``[word]``
    """
    if not weights or not prompt:
        return prompt
    strengthen: List[str] = []
    weaken: List[str] = []
    lower = prompt.lower()
    for key, raw_w in weights.items():
        try:
            w = float(raw_w)
        except Exception:
            continue
        en = IMAGERY_DICT.get(key) or key
        if w >= 1.5:
            tag = f"({en}:{1.0 + w * 0.2:.2f})"
            if en.lower() in lower:
                pattern = re.compile(re.escape(en), re.IGNORECASE)
                prompt = pattern.sub(tag, prompt, count=1)
                lower = prompt.lower()
            else:
                strengthen.append(tag)
        elif 0.05 < w < 0.7:
            weaken.append(f"[{en}]")

    suffix = ""
    if strengthen:
        suffix += ", " + ", ".join(strengthen)
    if weaken:
        suffix += ", " + ", ".join(weaken) + " (de-emphasized)"
    return prompt + suffix


def pick_mood(text: str) -> str:
    """Detect dominant classical mood by keyword score; defaults to 'neutral'."""
    if not text:
        return "neutral"
    best, best_score = "neutral", 0
    for rule in POEM_MOOD_RULES:
        score = sum(1 for t in rule["triggers"] if t in text)
        if score > best_score:
            best, best_score = rule["mood"], score
    return best


def _pick_title(segment: str) -> str:
    found = detect_imagery_cn(segment)
    if not found:
        return ""
    generic = {
        "山", "水", "江", "云", "花", "月", "风", "雪", "日", "雾",
        "树", "林", "鸟", "草", "春", "夏", "秋", "冬", "红", "青", "碧", "金",
    }
    ordered = sorted(found, key=len, reverse=True)
    for k in ordered:
        if len(k) >= 2 and k not in generic:
            return k
    return ordered[0]


def _detect_style_cn(title: str) -> str:
    if not title:
        return "宋元山水构图，水墨晕染，留白典雅"
    if "工笔" in title or "宋画" in title:
        return "宋代工笔重彩，线条细腻，敷色典雅"
    if "敦煌" in title:
        return "敦煌壁画风格，矿物色温润，飞天线条流畅"
    if "水墨" in title:
        return "水墨写意，笔触洒脱，墨色浓淡相宜"
    return "宋元山水构图，水墨晕染，留白典雅"


def _lighting_for_mood(mood: str) -> str:
    table = {
        "heroic": "逆光高对比，赭金勾边，朱砂点睛，长笔横扫留飞白",
        "desolate_lonely": "侧逆冷光，薄雾氤氲，枯笔飞白，整体透出清冷孤寂",
        "prosperous": "顶光漫射，金光洒下，晕染通透，鳞次栉比人声鼎沸",
        "bleak": "月光斜照，残影萧索，淡墨淡彩大面积留白，枯枝如铁",
        "leisurely": "晨光斜穿林间，光斑落在水面，动静相衬，柔笔点染",
        "homesick": "月光倾泻，霜色映窗下，剪影式人物轮廓，柔光晕边",
        "neutral": "光线柔和，墨色温润，笔意含蓄",
    }
    return table.get(mood, table["neutral"])


def build_cn_from_quote(
    quote: str, title: str = "", mood: str = "neutral", role: str = "", style_sub: str = ""
) -> str:
    """Turn a poem quote into a concrete Chinese visual description without raw poem lines."""
    if mood in _LEGACY_MOOD:
        mood = _LEGACY_MOOD[mood]
    mood_rule = MOOD_MAP.get(mood, MOOD_MAP["neutral"])
    style = _detect_style_cn(style_sub) if style_sub else "宋元山水构图，水墨晕染，留白典雅"

    if not quote:
        cn = (title or "通篇意境") + "。" + mood_rule["palette"] + "，" + mood_rule["atmosphere"] + "。"
        if role and role in NARRATIVE_ROLE_INFO:
            cn += NARRATIVE_ROLE_INFO[role] + "。"
        cn += "宋代院体水墨，" + style + "。"
        return cn

    found = detect_imagery_cn(quote)
    scene_parts = [IMAGERY_SCENE[k] for k in found if k in IMAGERY_SCENE]
    if not scene_parts:
        scene_parts = (
            ["由「" + "、".join(found[:5]) + "」构成的意境"]
            if found
            else ["一片苍茫的古意，笔墨萧疏"]
        )

    core = "，".join(scene_parts[:3])
    cn = core + "。" + mood_rule["palette"] + "，" + mood_rule["atmosphere"] + "。"
    if role and role in NARRATIVE_ROLE_INFO:
        cn += NARRATIVE_ROLE_INFO[role] + "。"
    cn += "宋代院体水墨，" + style + "。"
    cn += _lighting_for_mood(mood) + "。"
    cn += (
        "低饱和度"
        + mood_rule["palette"].replace("色调", "")
        + "配色，古绢本纹理质感，8K超清，笔触细腻，运笔含蓄，墨色层次晕染自然。"
    )
    return cn


def storyboard_user_prompt(poem: str) -> str:
    return (
        "请根据下面这首古典诗词，按上中下分镜生成AI绘画提示词：\n\n"
        "【诗词原文】\n"
        + poem
        + "\n\n要求：\n"
        "- 每段分镜的 cn 描述控制在 150 字以内\n"
        "- 画面统一使用宋代院体水墨风格（低饱和矿物颜料色调、宋元山水构图、水墨晕染、留白典雅）\n"
        "- 禁止出现任何现代建筑、畸型人物元素\n"
        "- 分镜按「开篇全景铺陈 → 中段聚焦核心标志性意象 → 末段落地人文市井风情」的叙事逻辑，分段数由你根据诗词长度判断（2-4段）\n"
        "输出严格 JSON 数组（无 Markdown 代码块、无其他解释文字）：\n"
        '[{"title":"原诗中的具体意象词","quote":"原诗原句(≥8字)","cn":"中文画面描述"}]'
    )


def rule_storyboard(poem: str) -> List[Dict[str, str]]:
    """Deterministic 3-layer storyboard engine (1-4 frames)."""
    if not poem or not poem.strip():
        return [
            {
                "key": "A",
                "title": "通篇意境",
                "quote": "",
                "cn": "国风水墨古画。宋元山水构图，水墨晕染，留白典雅。",
                "role": "篇",
            }
        ]

    sents = [s.strip() for s in re.findall(r"[^。！？\n]+[。！？]?", poem) if s.strip()]
    if not sents:
        sents = [poem.strip()]

    contrast_words = ("昔", "今", "旧", "曾", "当年", "而今", "回想", "忆", "旧时", "想当年")
    has_contrast = any(w in poem for w in contrast_words) and len(sents) >= 2 and len(poem) > 30

    keys = "ABCDEFGH"
    out: List[Dict[str, str]] = []

    def make_frame(idx: int, title: str, quote: str, cn: str, role: str) -> Dict[str, str]:
        return {
            "key": keys[idx] if idx < len(keys) else str(idx + 1),
            "title": title,
            "quote": quote,
            "cn": cn,
            "role": role,
        }

    def roles_for(n: int) -> List[str]:
        if n == 1:
            return ["篇"]
        if n == 2:
            return ["起", "合"]
        if n == 3:
            return ["起", "承", "合"]
        roles = ["起"]
        for j in range(n - 2):
            roles.append("转" if j % 2 == 0 else "承")
        roles.append("合")
        return roles[:n]

    poem_mood = pick_mood(poem)

    if has_contrast:
        half = max(1, len(sents) // 2)
        qa = " ".join(sents[:half]).strip()
        qb = " ".join(sents[half:]).strip()
        mood_a = pick_mood(qa) if pick_mood(qa) != "neutral" else "prosperous"
        mood_b = pick_mood(qb) if pick_mood(qb) != "neutral" else "bleak"
        out.append(
            make_frame(0, _pick_title(qa) or "昔日繁华", qa[:80], build_cn_from_quote(qa, "", mood_a, "起"), "起")
        )
        out.append(
            make_frame(1, _pick_title(qb) or "今朝萧索", qb[:80], build_cn_from_quote(qb, "", mood_b, "合"), "合")
        )
    elif len(sents) == 1:
        out.append(
            make_frame(
                0,
                _pick_title(poem) or "通篇意境",
                sents[0],
                build_cn_from_quote(poem, "", poem_mood, "篇"),
                "篇",
            )
        )
    else:
        n = 2 if len(sents) <= 3 else 3
        chunk = max(1, (len(sents) + n - 1) // n)
        roles = roles_for(n)
        for i in range(n):
            segs = sents[i * chunk : (i + 1) * chunk]
            if not segs:
                continue
            quote = " ".join(segs).strip()
            role = roles[i] if i < len(roles) else "承"
            out.append(
                make_frame(
                    i,
                    _pick_title(quote) or f"第{i + 1}段",
                    quote[:80],
                    build_cn_from_quote(quote, "", poem_mood, role),
                    role,
                )
            )

    if not out:
        out = [make_frame(0, "通篇意境", poem, build_cn_from_quote(poem, "", poem_mood, "篇"), "篇")]
    return out


def parse_storyboard(raw: str, poem: str = "") -> Optional[List[Dict[str, str]]]:
    """Parse LLM storyboard JSON array and reject hallucinated quotes."""
    if not raw:
        return None
    m = re.search(r"\[\s*\{.*?\}\s*(?:,\s*\{.*?\}\s*)*\]", raw, re.S)
    if not m:
        return None
    try:
        arr = json.loads(m.group(0))
    except Exception:
        try:
            arr = json.loads(m.group(0).replace("'", '"'))
        except Exception:
            return None
    if not isinstance(arr, list):
        return None

    out: List[Dict[str, str]] = []
    keys = "ABCDEFGH"
    for i, it in enumerate(arr[:4]):
        if not isinstance(it, dict):
            continue
        title = re.sub(r"^[\s\"「『]+|[\s\"」』]+$", "", (it.get("title") or "").strip())[:24]
        quote = re.sub(r"^[\s\"「『]+|[\s\"」』]+$", "", (it.get("quote") or it.get("src") or "").strip())
        cn = (it.get("cn") or it.get("prompt") or it.get("description") or "").strip()
        if poem and quote and len(quote) >= 4:
            if quote not in poem:
                poem_clean = re.sub(r"[，。！？；\s\n]", "", poem)
                quote_clean = re.sub(r"[，。！？；\s\n]", "", quote)
                if len(quote_clean) >= 4 and quote_clean not in poem_clean:
                    continue
        cn = re.sub(r"^[\s\"「『]+|[\s\"」』]+$", "", cn)
        cn = re.sub(r"\s+", " ", cn)
        if not cn or len(cn) < 12:
            continue
        out.append(
            {
                "key": keys[i] if i < len(keys) else str(i + 1),
                "title": title or f"第{i + 1}幅",
                "quote": quote,
                "cn": cn[:200],
            }
        )
    return out or None


def storyboard(
    poem: str,
    llm: Optional[Any] = None,
    use_llm: bool = False,
    log_fn: Optional[Callable[[str], None]] = None,
) -> List[Dict[str, str]]:
    """Build 1-4 storyboard frames (rule-based by default, optional LLM path)."""
    if not poem or not poem.strip():
        return rule_storyboard(poem)

    if use_llm and llm is not None:
        for attempt, (do_sample, temp) in enumerate([(False, 0.0), (True, 0.3)]):
            messages = [
                {"role": "system", "content": STORYBOARD_SYS},
                {"role": "user", "content": storyboard_user_prompt(poem)},
            ]
            raw = llm.generate(messages, max_len=1200, do_sample=do_sample, temperature=temp)
            if raw:
                frames = parse_storyboard(raw, poem)
                if frames:
                    if log_fn:
                        log_fn(f"Storyboard LLM succeeded on attempt {attempt + 1} ({len(frames)} frames)")
                    return frames

    frames = rule_storyboard(poem)
    if log_fn:
        log_fn(f"Storyboard rule engine produced {len(frames)} frame(s)")
    return frames


def refine_prompt(
    poem: str,
    llm: Optional[Any] = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Tuple[str, str, str, List[Dict[str, Any]]]:
    """Convert a Chinese poem into an English image-generation prompt.

    Returns ``(english_prompt, reason, raw_output, trace)``.
    Always returns a valid English prompt (falling back to the imagery dictionary
    when no LLM is available or LLM attempts fail validation).
    """
    trace: List[Dict[str, Any]] = []
    last_raw = ""

    if llm is not None:
        messages = [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": f"Poem: {poem}"},
        ]
        plans = [(False, 0.0), (True, 0.2), (True, 0.5)]
        for attempt, (do_sample, temp) in enumerate(plans):
            raw = llm.generate(messages, max_len=400, do_sample=do_sample, temperature=temp)
            if not raw:
                if attempt == 0:
                    break
                continue
            last_raw = raw.strip()
            cleaned = clean_english(last_raw)
            cn = len(re.findall(r"[\u4e00-\u9fff]", cleaned)) if cleaned else 99
            trace.append(
                {
                    "attempt": attempt + 1,
                    "strategy": f"do_sample={do_sample}, temp={temp}",
                    "raw": last_raw,
                    "cleaned": cleaned or "",
                    "chinese_chars": cn,
                    "passed": cleaned is not None,
                }
            )
            if cleaned is not None:
                return ensure_imagery(cleaned, poem), "ok", last_raw, trace

    if log_fn:
        log_fn("Using deterministic classical imagery fallback prompt")
    return fallback_prompt(poem), "rule_fallback", last_raw, trace


def expand_prompt(
    poem: str,
    llm: Optional[Any] = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Tuple[str, str]:
    """Expand a poem into a richly detailed English prompt."""
    if llm is not None:
        messages = [
            {"role": "system", "content": SYS_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Poem: {poem}\n"
                    "Make the description especially rich and detailed, and explicitly "
                    "name every imagery element from the poem."
                ),
            },
        ]
        for do_sample, temp in [(False, 0.0), (True, 0.3)]:
            out = llm.generate(messages, max_len=500, do_sample=do_sample, temperature=temp)
            if not out:
                break
            en = expand_clean(out)
            if en:
                return "", ensure_imagery(en, poem)

    en, _reason, _raw, _tr = refine_prompt(poem, llm=llm, log_fn=log_fn)
    return "", ensure_imagery(en, poem)


def parse_plans(raw: str) -> Optional[List[Dict[str, str]]]:
    if not raw:
        return None
    plans: List[Dict[str, str]] = []
    for key in ["A", "B", "C"]:
        m = re.search(rf"方案\s*{key}\s*[:：]\s*(.+?)(?=方案\s*[ABC]\s*[:：]|$)", raw, re.S)
        if m:
            t = re.sub(r"^[\s\"「『]+|[\s\"」』]+$", "", m.group(1).strip())
            t = re.sub(r"\s+", " ", t)
            if 10 <= len(t) <= 220:
                plans.append({"key": key, "cn": t})
    if len(plans) >= 3:
        return plans
    parts = [p.strip() for p in re.split(r"[。\n]\s*", raw) if 10 <= len(p.strip()) <= 220]
    return [{"key": chr(65 + i), "cn": p} for i, p in enumerate(parts[:3])] or None


def fallback_plans(poem: str) -> List[Dict[str, str]]:
    found = detect_imagery_cn(poem)
    scenery = "、".join(found[:6]) if found else "古诗意境"
    mood = pick_mood(poem)
    mood_rule = MOOD_MAP.get(mood, MOOD_MAP["neutral"])
    return [
        {
            "key": "A",
            "cn": f"国风水墨场景：{scenery}，空灵悠远，宋元山水构图，水墨晕染，雅致留白。",
        },
        {
            "key": "B",
            "cn": f"诗中人物视角：诗中行客独立于{scenery}之中，神情含蓄，衣袂轻扬，气韵生动。",
        },
        {
            "key": "C",
            "cn": f"整体氛围：{mood_rule['palette']}，{mood_rule['atmosphere']}，围绕{scenery}展开，墨韵典雅。",
        },
    ]


def plan_prompts(poem: str, llm: Optional[Any] = None) -> List[Dict[str, str]]:
    """Generate 3 distinct Chinese scene plans (A: scene, B: emotion, C: mood)."""
    if llm is not None:
        messages = [
            {"role": "system", "content": PLAN_SYS_PROMPT},
            {"role": "user", "content": f"古诗：{poem}"},
        ]
        for do_sample, temp in [(False, 0.0), (True, 0.3)]:
            out = llm.generate(messages, max_len=600, do_sample=do_sample, temperature=temp)
            if not out:
                break
            plans = parse_plans(out)
            if plans and len(plans) >= 3:
                return plans[:3]
    return fallback_plans(poem)


def cn_to_en(prompt_cn: str, poem: str = "", llm: Optional[Any] = None) -> str:
    """Translate an edited Chinese scene prompt into English for ComfyUI."""
    if not prompt_cn:
        return ""
    if llm is not None:
        messages = [
            {"role": "system", "content": CN_TO_EN_SYS},
            {"role": "user", "content": prompt_cn},
        ]
        for do_sample, temp in [(False, 0.0), (True, 0.3)]:
            out = llm.generate(messages, max_len=400, do_sample=do_sample, temperature=temp)
            if not out:
                break
            cleaned = clean_english(out)
            if cleaned:
                return ensure_imagery(cleaned, poem or prompt_cn)
    # Deterministic fallback: never send raw Chinese to Stable Diffusion
    return fallback_prompt(poem or prompt_cn)


def auto_negative_prompt(
    poem: str,
    mood: str = "neutral",
    scene_cn: str = "",
    llm: Optional[Any] = None,
) -> Tuple[str, bool]:
    """Generate mood-aware Guofeng negative prompt. Returns ``(negative, used_llm)``."""
    if mood in _LEGACY_MOOD:
        mood = _LEGACY_MOOD[mood]
    if mood == "neutral" and poem:
        mood = pick_mood(poem)

    extras: List[str] = []
    used_llm = False
    if llm is not None:
        sys_msg = (
            "You are a Stable Diffusion negative-prompt engineer for classical Chinese ink-wash art. "
            "Output 6 to 10 comma-separated English negative terms tailored to the poem's mood "
            "(no numbering, no explanation, no Chinese)."
        )
        user_msg = f"Poem: {poem}\nScene: {scene_cn or '(none)'}\nMood: {mood}"
        out = llm.generate(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
            max_len=120,
            do_sample=True,
            temperature=0.4,
        )
        if out:
            out = re.sub(r"<think>.*?</think>", "", out, flags=re.DOTALL).strip()
            m = re.search(r"[\u4e00-\u9fff]", out)
            if m:
                out = out[: m.start()].rstrip(" ,.;:")
            parts = [
                t.strip().lower()
                for t in re.split(r"[,，;；/、\n]+", re.sub(r"\s+", " ", out))
                if t.strip() and re.search(r"[a-z]", t) and len(t.strip()) >= 3
            ]
            if parts:
                extras = parts[:12]
                used_llm = True

    if not extras:
        fallback = {
            "heroic": "soft lines, weak contrast, dull colors, muddy composition",
            "desolate_lonely": "bright vivid colors, neon, cheerful, sunny atmosphere",
            "prosperous": "empty desolate, dark mood, ruined, abandoned, post-apocalyptic",
            "bleak": "bright sunshine, colorful, vibrant, modern, cheerful people",
            "leisurely": "chaotic, busy, urban, dramatic lighting, dark mood",
            "homesick": "cheerful festival, bright party, urban, modern interior",
            "neutral": "modern elements, anachronism, vivid neon, photorealistic",
        }
        extras = fallback.get(mood, fallback["neutral"]).split(", ")

    merged = list(dict.fromkeys(extras + GUOFENG_STATIC_NEG.split(", ")))
    return ", ".join(merged[:25]), used_llm


def optimize_prompt(
    poem: str,
    prompt_cn: str = "",
    prompt_en: str = "",
    mood: str = "neutral",
    llm: Optional[Any] = None,
) -> Dict[str, Any]:
    """Identify missing imagery / style drift and produce an improved prompt."""
    if mood in _LEGACY_MOOD:
        mood = _LEGACY_MOOD[mood]
    if mood == "neutral":
        mood = pick_mood(poem)

    found = detect_imagery_cn(poem)
    lower_en = (prompt_en or "").lower()
    diffs: List[Dict[str, str]] = []
    missing_phrases: List[str] = []

    for k in found:
        short = IMAGERY_DICT.get(k, "")
        rich = IMAGERY_RICH.get(k, short)
        if short and short.lower() not in lower_en and rich.lower() not in lower_en:
            diffs.append(
                {
                    "type": "元素缺失",
                    "problem": f"英文提示词缺少核心意象「{k}」",
                    "fix": f"补充强化 {rich}",
                }
            )
            missing_phrases.append(f"({rich}:1.3)")

    new_en = prompt_en.strip()
    new_cn = prompt_cn.strip() or build_cn_from_quote(poem, mood=mood)

    if llm is not None and (prompt_en or prompt_cn):
        sys_msg = (
            "Rewrite the English image prompt so it faithfully captures every imagery element "
            "and the classical Chinese ink-wash mood of the poem. Output ONLY the improved English prompt."
        )
        user_msg = (
            f"Poem: {poem}\nMood: {mood}\nCurrent English prompt: {prompt_en}\n"
            f"Issues: {json.dumps(diffs, ensure_ascii=False)}"
        )
        rewritten = llm.generate(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
            max_len=400,
            do_sample=True,
            temperature=0.3,
        )
        cleaned = clean_english(rewritten or "")
        if cleaned:
            new_en = cleaned

    if not new_en:
        new_en = fallback_prompt(poem)
    elif missing_phrases:
        new_en = new_en.rstrip(",. ") + ", " + ", ".join(missing_phrases[:4])

    if "ink wash" not in new_en.lower():
        new_en = new_en.rstrip(",. ") + ", " + STYLE_ANCHOR_EN

    extra_neg, _ = auto_negative_prompt(poem, mood=mood, scene_cn=new_cn, llm=None)

    return {
        "mood": mood,
        "diffs": diffs,
        "new_cn": new_cn,
        "new_en": new_en,
        "extra_negative": extra_neg,
    }
