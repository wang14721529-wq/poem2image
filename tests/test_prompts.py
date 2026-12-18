"""Tests for classical poem imagery, mood, storyboard, prompt building, and LLM client."""

from __future__ import annotations

from poem2image.config import AppConfig
from poem2image.llm import LLMClient
from poem2image.prompts import (
    apply_weights,
    auto_negative_prompt,
    clean_english,
    cn_to_en,
    detect_imagery_cn,
    ensure_imagery,
    expand_prompt,
    fallback_prompt,
    optimize_prompt,
    parse_plans,
    parse_storyboard,
    pick_mood,
    plan_prompts,
    refine_prompt,
    rule_storyboard,
    storyboard,
    style_of,
    style_sub_words,
)


AUTUMN_POEM = "枯藤老树昏鸦，小桥流水人家。古道西风瘦马，夕阳西下，断肠人在天涯。"
YANGZHOU_POEM = (
    "过春风十里，尽荠麦青青。自胡马窥江去后，废池乔木，犹厌言兵。"
    "渐黄昏，清角吹寒，都在空城。昔日繁华，而今萧索。"
)


def test_detect_imagery_longest_match_first():
    found = detect_imagery_cn("床前明月光，疑是地上霜。")
    assert "明月" in found
    assert "霜" in found
    # Single-character '月' must not duplicate '明月'
    assert "月" not in found


def test_ensure_imagery_appends_missing_core_elements():
    out = ensure_imagery("a quiet mountain landscape in ink wash", AUTUMN_POEM)
    assert "dusk crows" in out.lower()
    assert "lean horse" in out.lower()


def test_fallback_prompt_is_english_and_contains_imagery():
    en = fallback_prompt(AUTUMN_POEM)
    assert "withered vine" in en.lower()
    assert "lean horse" in en.lower()
    assert not any("\u4e00" <= c <= "\u9fff" for c in en)


def test_clean_english_strips_reasoning_and_chinese():
    raw = "<think>let me think</think>English prompt: Misty pine mountains under bright silver moonlight over clear spring water。这是说明"
    cleaned = clean_english(raw)
    assert cleaned is not None
    assert cleaned.startswith("Misty pine mountains")
    assert "说明" not in cleaned
    assert clean_english("全是中文没有英文") is None


def test_apply_weights_reinforce_and_weaken():
    prompt = "withered vine, dusk crow, small bridge, setting sun"
    weighted = apply_weights(prompt, {"昏鸦": 1.8, "小桥": 0.5, "瘦马": 2.0})
    assert "(dusk crow:1.36)" in weighted
    assert "(lean horse:1.40)" in weighted
    assert "[small bridge]" in weighted


def test_pick_mood_and_styles():
    assert pick_mood("君不见黄河之水天上来，烹羊宰牛且为乐，会须一饮三百杯。") == "heroic"
    assert pick_mood("寻寻觅觅，冷冷清清，凄凄惨惨戚戚。梧桐更兼细雨。") == "desolate_lonely"
    assert pick_mood("烟柳画桥，风帘翠幕，参差十万人家。三秋桂子，十里荷花。") == "prosperous"
    assert pick_mood("床前明月光，疑是地上霜。举头望明月，低头思故乡。") == "homesick"
    assert style_of("moxin_ink_wash_xl.safetensors") == "国风水墨风"
    assert "gongbi" in style_sub_words("宋画工笔").lower()


def test_rule_storyboard_contrast_and_multi_sentence():
    frames = rule_storyboard(YANGZHOU_POEM)
    assert len(frames) == 2
    assert frames[0]["role"] == "起"
    assert frames[1]["role"] == "合"
    assert frames[0]["quote"]

    multi = rule_storyboard("空山新雨后，天气晚来秋。明月松间照，清泉石上流。竹喧归浣女，莲动下渔舟。")
    assert 2 <= len(multi) <= 3
    assert all(f["cn"] for f in multi)


def test_parse_storyboard_rejects_hallucinated_quote():
    raw = (
        '[{"title":"明月松间","quote":"明月松间照，清泉石上流","cn":"秋雨初霁的空山，明月照松林，宋代院体水墨构图。"},'
        '{"title":"幻觉句","quote":"完全不存在于原诗的句子","cn":"这里应该被校验过滤掉的画面描述。"}]'
    )
    parsed = parse_storyboard(raw, "空山新雨后，天气晚来秋。明月松间照，清泉石上流。")
    assert parsed is not None
    assert len(parsed) == 1
    assert parsed[0]["title"] == "明月松间"


def test_auto_negative_and_optimize_without_llm():
    neg, used_llm = auto_negative_prompt(AUTUMN_POEM, llm=None)
    assert used_llm is False
    assert "modern buildings" in neg
    assert "watermark" in neg

    opt = optimize_prompt(AUTUMN_POEM, prompt_en="ancient road at dusk")
    assert opt["diffs"]
    assert "ink wash" in opt["new_en"].lower()
    assert opt["extra_negative"]


def test_plans_and_cn_to_en_fallback():
    plans = plan_prompts(AUTUMN_POEM, llm=None)
    assert len(plans) == 3
    assert [p["key"] for p in plans] == ["A", "B", "C"]
    assert parse_plans("方案A：古道残阳与枯藤老树水墨长卷。\n方案B：断肠游子牵瘦马独行西风。\n方案C：低饱和冷暖暮色交织的苍凉意境。") is not None

    en = cn_to_en("枯藤老树与昏鸦的黄昏水墨画", poem=AUTUMN_POEM, llm=None)
    assert "withered vine" in en.lower()


def test_openai_compatible_mock_llm(mock_llm):
    url, state = mock_llm
    cfg = AppConfig(llm_mode="openai", llm_api_base=url, llm_model="qwen2.5:1.5b")
    client = LLMClient(cfg)

    prompt_en, reason, raw, trace = refine_prompt(AUTUMN_POEM, llm=client)
    assert reason == "ok"
    assert "dusk crows" in prompt_en.lower()
    assert len(trace) == 1
    assert len(state.calls) == 1

    _cn, expanded = expand_prompt(AUTUMN_POEM, llm=client)
    assert "withered vine" in expanded.lower()

    state.next_reply = '[{"title":"明月松间","quote":"明月松间照，清泉石上流","cn":"空山秋雨后月照松林，清泉石上流淌，宋代院体水墨风格，冷月清辉。"}]'
    frames = storyboard("空山新雨后，天气晚来秋。明月松间照，清泉石上流。", llm=client, use_llm=True)
    assert len(frames) == 1
    assert frames[0]["title"] == "明月松间"
