"""Definitions and OCR body-text fallback matcher for Logic P-idol unique P-items."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple


_LOGIC_BODY_TRANS = str.maketrans("０１２３４５６７８９＋％．（）", "0123456789+%.()")


def _build_logic_aliases(name: str) -> Tuple[str, ...]:
    """Build canonical, fullwidth-plus, ASCII-exclamation, and stripped-punctuation aliases."""
    is_upgraded = name.endswith("+")
    stem = name[:-1] if is_upgraded else name

    stems: List[str] = [stem]
    if "！" in stem:
        stems.extend((stem.replace("！", "!"), stem.replace("！", "")))
    if "～" in stem:
        stems.extend((stem.replace("～", "〜"), stem.replace("～", "ー"), stem.replace("～", "")))
    if "「" in stem or "」" in stem:
        stems.append(stem.replace("「", "").replace("」", ""))
    if "・" in stem:
        stems.append(stem.replace("・", ""))
    if "、" in stem:
        stems.append(stem.replace("、", ""))
    if "（" in stem or "）" in stem:
        stems.extend(
            (
                stem.replace("（", "(").replace("）", ")"),
                stem.replace("（", "").replace("）", ""),
            )
        )

    out: List[str] = []
    for st in dict.fromkeys(stems):
        if not st:
            continue
        if is_upgraded:
            out.append(f"{st}+")
            out.append(f"{st}＋")
        else:
            out.append(st)
    return tuple(dict.fromkeys(out))


def _make_logic_p_item_def(
    item_id: int,
    name: str,
    rarity: str,
    p_idol_id: int,
    upgraded: bool,
    upgrade_pair_id: Optional[int],
    description: str,
) -> Dict[str, Any]:
    entry: Dict[str, Any] = {
        "item_id": item_id,
        "name": name,
        "aliases": _build_logic_aliases(name),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": rarity,
        "p_idol_id": p_idol_id,
        "upgraded": upgraded,
        "description": description,
    }
    if upgrade_pair_id is not None:
        entry["upgrade_pair_id"] = int(upgrade_pair_id)
    return entry


# All Logic DSL P-idols (excl. April Fools #132 and the 16 legacy SSRs in loadout_scanner.py).
_LOGIC_P_ITEM_RAW_SPECS: Tuple[Tuple[int, str, str, int, bool, Optional[int], str], ...] = (
    (539, "トップスターの輝き+", "SSR", 175, True, None, "直接効果でやる気が2回増加時、好印象増加量追加+1（1ターン）・体力回復1・固定元気+3・やる気消費1"),
    (536, "夢中にさせる輝き", "SSR", 174, False, 537, "レッスン開始時、次に使用する伝われ～～～っ！の効果をもう1回発動（1回）・固定体力消費1（レッスン内1回）"),
    (537, "夢中にさせる輝き+", "SSR", 174, True, 536, "レッスン開始時、やる気+1・次に使用する伝われ～～～っ！の効果をもう1回発動（1回）（レッスン内1回）"),
    (530, "零れ落ちるメロディ", "SSR", 171, False, 531, "アクティブスキルカード使用時、ランダムな山札か捨札にあるアクティブスキルカード2枚を手札に移動・スキルカード使用数追加+1・固定体力消費1（レッスン内1回）"),
    (531, "零れ落ちるメロディ+", "SSR", 171, True, 530, "アクティブスキルカード使用時、ランダムな山札か捨札にあるアクティブスキルカード2枚を手札に移動・スキルカード使用数追加+1・元気+2（レッスン内1回）"),
    (496, "規格外の魅力", "SSR", 159, False, 497, "やる気が5以上の場合、メンタルスキルカードを2回使用するごとに、やる気+4・消費体力削減1（レッスン内2回）"),
    (497, "規格外の魅力+", "SSR", 159, True, 496, "やる気が5以上の場合、メンタルスキルカードを2回使用するごとに、やる気+5・好印象+1・消費体力削減1（レッスン内2回）"),
    (480, "可能性の標", "SSR", 153, False, 481, "残り2ターン以内のターン開始時、元気の65%分パラメータ上昇・固定体力消費2"),
    (481, "可能性の標+", "SSR", 153, True, 480, "残り2ターン以内のターン開始時、元気の80%分パラメータ上昇・固定体力消費2"),
    (395, "箱庭のバラ", "SSR", 128, False, 396, "メンタルスキルカード使用後、好印象が6以上の場合、元気+4・好印象+1（レッスン内2回）"),
    (396, "箱庭のバラ+", "SSR", 128, True, 395, "メンタルスキルカード使用後、好印象が6以上の場合、元気+4・好印象+2（レッスン内2回）"),
    (333, "アイドルになりたい", "SSR", 110, False, 334, "直接効果で好印象が7以上増加後、元気が30以上の場合、好印象の250%分パラメータ上昇・体力回復3（レッスン内2回）"),
    (334, "アイドルになりたい+", "SSR", 110, True, 333, "直接効果で好印象が7以上増加後、元気が30以上の場合、好印象の250%分パラメータ上昇・体力回復3（レッスン内3回）"),
    (327, "シェアハピ缶バッジ", "SSR", 108, False, 328, "2ターンごとに、体力回復3・好印象+1（レッスン内2回）"),
    (328, "シェアハピ缶バッジ+", "SSR", 108, True, 327, "2ターンごとに、体力回復3・好印象+2（レッスン内2回）"),
    (323, "ミラクルヘッド", "SSR", 107, False, 324, "ターン開始時、やる気増加量増加+50%（3ターン）・次のターン、元気+2・固定体力消費2（レッスン内1回）"),
    (324, "ミラクルヘッド+", "SSR", 107, True, 323, "ターン開始時、やる気増加量増加+50%（3ターン）・次のターン、元気+2（レッスン内1回）"),
    (311, "咲き誇る星", "SSR", 103, False, 312, "メンタルスキルカード使用後、元気が30以上の場合、元気の50%分好印象増加・好印象+2（レッスン内1回）"),
    (312, "咲き誇る星+", "SSR", 103, True, 311, "メンタルスキルカード使用後、元気が30以上の場合、元気の50%分好印象増加・好印象+5（レッスン内1回）"),
    (297, "太陽を追い越す歌声", "SSR", 98, False, 298, "ひなたぼっこ使用時、やる気+15・消費体力減少5ターン・パラメータ上昇量減少75%（2ターン）・3ターン後、パラメータ上昇量増加50%（4ターン）（レッスン内1回）"),
    (298, "太陽を追い越す歌声+", "SSR", 98, True, 297, "ひなたぼっこ使用時、やる気+15・消費体力減少5ターン・パラメータ上昇量減少50%（2ターン）・3ターン後、パラメータ上昇量増加50%（5ターン）（レッスン内1回）"),
    (289, "シルヴェスタ出撃！", "SSR", 96, False, 290, "2ターンごとのターン終了時、除外にあるスキルカードが8枚以下の場合、好印象強化+70%（3ターン）・固定体力消費1"),
    (290, "シルヴェスタ出撃！+", "SSR", 96, True, 289, "2ターンごとのターン終了時、除外にあるスキルカードが8枚以下の場合、好印象強化+70%（3ターン）"),
    (253, "雨上がりの花", "SSR", 88, False, 254, "ターン開始時、やる気+9・固定体力消費4・3ターン後、不安5ターン（レッスン内1回）"),
    (254, "雨上がりの花+", "SSR", 88, True, 253, "ターン開始時、やる気+10・固定体力消費3・3ターン後、不安5ターン（レッスン内1回）"),
    (249, "一番星の挑戦状", "SSR", 87, False, 250, "スキルカード使用後、好印象が6以上の場合、好印象+2・やる気+2・固定体力消費1（レッスン内3回）"),
    (250, "一番星の挑戦状+", "SSR", 87, True, 249, "スキルカード使用後、好印象が6以上の場合、好印象+2・やる気+2（レッスン内3回）"),
    (231, "春のおとずれ", "SSR", 81, False, 232, "スキルカードコストで強化状態を消費した時、好印象が3以上の場合、好印象+2・やる気+1・固定体力消費1（レッスン内4回）"),
    (232, "春のおとずれ+", "SSR", 81, True, 231, "スキルカードコストで強化状態を消費した時、好印象が3以上の場合、好印象+2・やる気+1（レッスン内4回）"),
    (217, "翼", "SSR", 76, False, 218, "リスタート使用後、元気が7以上の場合、好印象1.5倍・次のターン、除外にあるまた、飛べるを手札に移動・固定体力消費2（レッスン内2回）"),
    (218, "翼+", "SSR", 76, True, 217, "リスタート使用後、元気が7以上の場合、好印象1.5倍・次のターン、除外にあるまた、飛べるを手札に移動（レッスン内2回）"),
    (210, "選びとった熱", "SSR", 73, False, 211, "えいえいおー使用時、体力が50%以上の場合、やる気+2・スキルカード使用数追加+1・最大体力の15%分固定体力消費（レッスン内5回）"),
    (211, "選びとった熱+", "SSR", 73, True, 210, "えいえいおー使用時、体力が50%以上の場合、やる気+3・スキルカード使用数追加+1・最大体力の15%分固定体力消費（レッスン内5回）"),
    (208, "描いた夢へのあゆみ", "SSR", 72, False, 209, "ゆるふわおしゃべり使用時、ターン追加+1・元気1.5倍・固定体力消費2（レッスン内1回）"),
    (209, "描いた夢へのあゆみ+", "SSR", 72, True, 208, "ゆるふわおしゃべり使用時、ターン追加+1・元気1.6倍（レッスン内1回）"),
    (192, "あたしだけの一番星", "SSR", 68, False, 193, "思い出し笑い使用後、好印象+2・スキルカード使用数追加+1・固定体力消費2（レッスン内3回）"),
    (193, "あたしだけの一番星+", "SSR", 68, True, 192, "思い出し笑い使用後、好印象+3・スキルカード使用数追加+1・固定体力消費1（レッスン内3回）"),
    (175, "費用0円愛情MAX", "SSR", 62, False, 176, "ターン開始時、やる気が5以上の場合、元気+4（レッスン内2回）"),
    (176, "費用0円愛情MAX+", "SSR", 62, True, 175, "ターン開始時、やる気が5以上の場合、元気+6（レッスン内2回）"),
    (145, "ぶきっちょコウモリ", "SSR", 52, False, 146, "3ターンごとに、好印象が3以上の場合、元気の90%分パラメータ上昇・やる気の160%分パラメータ上昇・好印象消費2（レッスン内3回）"),
    (146, "ぶきっちょコウモリ+", "SSR", 52, True, 145, "3ターンごとに、好印象が3以上の場合、元気の100%分パラメータ上昇・やる気の230%分パラメータ上昇・好印象消費2（レッスン内3回）"),
    (139, "スタイリッシュモード", "SSR", 50, False, 140, "ターン開始時、やる気が3以上の場合、好印象+3・やる気消費1（レッスン内3回）"),
    (140, "スタイリッシュモード+", "SSR", 50, True, 139, "ターン開始時、やる気が3以上の場合、好印象+3・やる気消費1（レッスン内4回）"),
    (132, "ぱたぱたうちわ", "SSR", 48, False, 133, "スキルカードを3回使用するごとに、元気+1・やる気+3（レッスン内2回）"),
    (133, "ぱたぱたうちわ+", "SSR", 48, True, 132, "スキルカードを3回使用するごとに、元気+2・やる気+4（レッスン内2回）"),
    (112, "ぱちぱち線香花火", "SSR", 40, False, 113, "3ターンごとに、好印象が6以上の場合、好印象の100%分元気増加・やる気+2・固定体力消費1（レッスン内4回）"),
    (113, "ぱちぱち線香花火+", "SSR", 40, True, 112, "3ターンごとに、好印象が6以上の場合、好印象の100%分元気増加・やる気+3・固定体力消費1"),
    (108, "敗れ知らずのポイ", "SSR", 38, False, 109, "ターン開始時、好印象が6以上の場合、体力回復4（レッスン内2回）"),
    (109, "敗れ知らずのポイ+", "SSR", 38, True, 108, "ターン開始時、好印象が6以上の場合、体力回復5（レッスン内2回）"),
    (98, "カエル印の扇風機", "SSR", 35, False, 99, "アクティブスキルカード使用後、やる気が12以上の場合、やる気の270%分パラメータ上昇・固定体力消費2（レッスン内4回）"),
    (99, "カエル印の扇風機+", "SSR", 35, True, 98, "アクティブスキルカード使用後、やる気が12以上の場合、やる気の340%分パラメータ上昇・固定体力消費2（レッスン内4回）"),
    (93, "勝ちへのこだわり", "SSR", 33, False, 94, "直接効果で体力が減少した時、好印象+2（レッスン内4回）"),
    (94, "勝ちへのこだわり+", "SSR", 33, True, 93, "直接効果で体力が減少した時、好印象+2"),
    (80, "これが、私", "SSR", 28, False, 81, "ターン終了時、好印象が10以上の場合、好印象の100%分パラメータ上昇・元気+3（レッスン内2回）"),
    (81, "これが、私+", "SSR", 28, True, 80, "ターン終了時、好印象が10以上の場合、好印象の100%分パラメータ上昇・元気+3（レッスン内3回）"),
    (57, "みちくさ研究ノート", "SSR", 26, False, 58, "残り2ターン以内のターン開始時、元気の50%分パラメータ上昇・固定体力消費1"),
    (58, "みちくさ研究ノート+", "SSR", 26, True, 57, "残り2ターン以内のターン開始時、元気の65%分パラメータ上昇・固定体力消費1"),
    (53, "ひみつ特訓カーデ", "SSR", 24, False, 54, "直接効果でやる気が増加後、やる気+3（レッスン内2回）"),
    (54, "ひみつ特訓カーデ+", "SSR", 24, True, 53, "直接効果でやる気が増加後、やる気+3（レッスン内3回）"),
    (51, "夢へのライフログ", "SSR", 23, False, 52, "ターン終了時、元気が7以上の場合、好印象1.5倍・好印象の30%分パラメータ上昇（レッスン内1回）"),
    (52, "夢へのライフログ+", "SSR", 23, True, 51, "ターン終了時、元気が7以上の場合、好印象1.5倍・好印象の100%分パラメータ上昇（レッスン内1回）"),
    (47, "ピッグドリーム貯金箱", "SSR", 21, False, 48, "スキルカード使用後、好印象が6以上の場合、好印象+3・スキルカード使用数追加+1（レッスン内1回）"),
    (48, "ピッグドリーム貯金箱+", "SSR", 21, True, 47, "スキルカード使用後、好印象が6以上の場合、好印象+5・スキルカード使用数追加+1（レッスン内1回）"),
    (354, "一筆入魂", "SR", 117, False, 355, "直接効果でやる気が増加後、好印象が6以上の場合、プライド（2ターン）・やる気+4（レッスン内1回）"),
    (355, "一筆入魂+", "SR", 117, True, 354, "直接効果でやる気が増加後、好印象が6以上の場合、プライド（3ターン）・やる気+5（レッスン内1回）"),
    (85, "柴犬ポシェット", "SR", 30, False, 86, "2ターンごとに、元気+5（レッスン内2回）"),
    (86, "柴犬ポシェット+", "SR", 30, True, 85, "2ターンごとに、元気+5（レッスン内3回）"),
    (39, "だれでもわかる入門書", "SR", 17, False, 40, "ターン開始時、元気が7以上の場合、やる気+5（レッスン内1回）"),
    (40, "だれでもわかる入門書+", "SR", 17, True, 39, "ターン開始時、元気が7以上の場合、やる気+6（レッスン内1回）"),
    (35, "しょげないハンカチ", "SR", 15, False, 36, "アクティブスキルカード使用後、元気の60%分パラメータ上昇・固定体力消費2（レッスン内2回）"),
    (36, "しょげないハンカチ+", "SR", 15, True, 35, "アクティブスキルカード使用後、元気の70%分パラメータ上昇・固定体力消費2（レッスン内2回）"),
    (33, "思い出ロボ", "SR", 14, False, 34, "ターン終了時、体力が50%以上の場合、好印象+3（レッスン内1回）"),
    (34, "思い出ロボ+", "SR", 14, True, 33, "ターン終了時、体力が50%以上の場合、好印象+4（レッスン内1回）"),
    (29, "お気にのスニーカー", "SR", 12, False, 30, "ターン終了時、元気が7以上の場合、好印象+4（レッスン内1回）"),
    (30, "お気にのスニーカー+", "SR", 12, True, 29, "ターン終了時、元気が7以上の場合、好印象+5（レッスン内1回）"),
    (302, "初陣の証・美鈴", "R", 100, False, 303, "ターン開始時、元気増加無効2ターン・3ターン後、やる気+8（レッスン内1回）"),
    (303, "初陣の証・美鈴+", "R", 100, True, 302, "ターン開始時、元気増加無効2ターン・3ターン後、やる気+10（レッスン内1回）"),
    (300, "初陣の証・星南", "R", 99, False, 301, "アクティブスキルカード使用時、やる気が5以上の場合、元気+1（やる気効果を1.4倍適用）・固定体力消費1（レッスン内2回）"),
    (301, "初陣の証・星南+", "R", 99, True, 300, "アクティブスキルカード使用時、やる気が5以上の場合、元気+1（やる気効果を1.4倍適用）（レッスン内2回）"),
    (154, "初恋の証・清夏", "R", 55, False, 155, "スキルカード使用後、やる気が8以上の場合、やる気の150%分パラメータ上昇・固定体力消費1（レッスン内2回）"),
    (155, "初恋の証・清夏+", "R", 55, True, 154, "スキルカード使用後、やる気が8以上の場合、やる気の210%分パラメータ上昇・固定体力消費1（レッスン内2回）"),
    (152, "初恋の証・麻央", "R", 54, False, 153, "ターン開始時、やる気が3以上の場合、好印象+3・やる気消費1（レッスン内1回）"),
    (153, "初恋の証・麻央+", "R", 54, True, 152, "ターン開始時、やる気が3以上の場合、好印象+3・やる気消費1（レッスン内2回）"),
    (130, "初心の証・莉波", "R", 47, False, 131, "スキルカードを3回使用するごとに、やる気+2（レッスン内2回）"),
    (131, "初心の証・莉波+", "R", 47, True, 130, "スキルカードを3回使用するごとに、やる気+3（レッスン内2回）"),
    (118, "初声の証・手毬", "R", 42, False, 119, "ターン終了時、好印象が6以上の場合、好印象の100%分パラメータ上昇（レッスン内2回）"),
    (119, "初声の証・手毬+", "R", 42, True, 118, "ターン終了時、好印象が6以上の場合、好印象の100%分パラメータ上昇（レッスン内3回）"),
    (116, "初声の証・咲季", "R", 41, False, 117, "直接効果で体力が減少した時、好印象+2（レッスン内2回）"),
    (117, "初声の証・咲季+", "R", 41, True, 116, "直接効果で体力が減少した時、好印象+2（レッスン内3回）"),
    (83, "テクノドッグ", "R", 29, False, 84, "スキルカード使用後、やる気が3以上の場合、やる気+2（レッスン内1回）"),
    (84, "テクノドッグ+", "R", 29, True, 83, "スキルカード使用後、やる気が3以上の場合、やる気+3（レッスン内1回）"),
    (21, "超絶あんみんマスク", "R", 8, False, 22, "最終ターンのターン開始時、元気の50%分パラメータ上昇・固定体力消費1"),
    (22, "超絶あんみんマスク+", "R", 8, True, 21, "最終ターンのターン開始時、元気の70%分パラメータ上昇・固定体力消費1"),
    (17, "願いを叶えるお守り", "R", 6, False, 18, "直接効果でやる気が増加後、やる気+2（レッスン内1回）"),
    (18, "願いを叶えるお守り+", "R", 6, True, 17, "直接効果でやる気が増加後、やる気+3（レッスン内1回）"),
    (15, "緑のお揃いブレス", "R", 5, False, 16, "直接効果で好印象が増加後、好印象+3（レッスン内1回）"),
    (16, "緑のお揃いブレス+", "R", 5, True, 15, "直接効果で好印象が増加後、好印象+5（レッスン内1回）"),
    (11, "ちびども手作りメダル", "R", 3, False, 12, "ターン終了時、好印象が6以上の場合、好印象+2（レッスン内2回）"),
    (12, "ちびども手作りメダル+", "R", 3, True, 11, "ターン終了時、好印象が6以上の場合、好印象+2（レッスン内3回）"),
)

LOGIC_KNOWN_P_ITEM_DEFS: List[Dict[str, Any]] = [
    _make_logic_p_item_def(*spec) for spec in _LOGIC_P_ITEM_RAW_SPECS
]


def _normalize_logic_body(norm_body: str) -> str:
    """Normalize OCR body text across line breaks, pipes, middle dots, and fullwidth symbols."""
    s = (norm_body or "").translate(_LOGIC_BODY_TRANS)
    # Guard digit-digit line boundaries before stripping separators so adjacent numbers never fuse.
    s = re.sub(r"(?<=\d)[\s|｜・]+(?=\d)", "\x00", s)
    return re.sub(r"[\s|｜・]+", "", s).replace("\x00", "・")


def match_logic_p_item_by_body(norm_body: str, *, p_idol_id: Optional[int] = None) -> Optional[int]:
    """Deterministic OCR body-text fallback matcher for all newly adapted Logic P-idol P-items."""
    nb = _normalize_logic_body(norm_body)
    if not nb:
        return None
    pid_i = int(p_idol_id) if p_idol_id is not None else None

    # Named-card & unique mechanic triggers first
    if "ひなたぼっこ使用時" in nb:
        return 298 if ("パラメータ上昇量減少50%" in nb or "増加50%(5ターン)" in nb) else 297
    if "リスタート使用後" in nb or "また、飛べる" in nb:
        return 217 if "固定体力消費" in nb else 218
    if "えいえいおー使用時" in nb:
        return 211 if "やる気+3" in nb else 210
    if "ゆるふわおしゃべり使用時" in nb:
        return 209 if ("元気1.6倍" in nb or "1.6倍" in nb) else 208
    if "思い出し笑い使用後" in nb:
        return 193 if ("好印象+3" in nb or "固定体力消費1" in nb) else 192
    if "やる気増加量増加+50%" in nb and ("3ターン" in nb or "次のターン、元気+2" in nb) and "好印象増加量増加" not in nb:
        return 323 if "固定体力消費" in nb else 324
    if "除外にあるスキルカードが8枚以下" in nb or ("2ターンごとのターン終了時" in nb and "好印象強化+70%" in nb):
        return 289 if "固定体力消費" in nb else 290
    if "不安5ターン" in nb:
        return 254 if ("やる気+10" in nb or "固定体力消費3" in nb) else 253
    if "プライド" in nb and "直接効果でやる気が増加後" in nb:
        return 355 if ("プライド(3ターン)" in nb or "やる気+5" in nb) else 354
    if "元気増加無効2ターン" in nb and "3ターン後" in nb and "やる気+" in nb:
        return 303 if "やる気+10" in nb else 302
    if "やる気効果を1.4倍" in nb:
        return 300 if "固定体力消費" in nb else 301
    if "スキルカードコストで強化状態を消費した時" in nb and "好印象が3以上" in nb:
        return 231 if "固定体力消費" in nb else 232
    if "直接効果で好印象が7以上増加後" in nb or ("好印象の250%分パラメータ上昇" in nb and "元気が30以上" in nb):
        return 334 if "レッスン内3回" in nb else 333
    if "メンタルスキルカード使用後" in nb and "元気の50%分好印象増加" in nb:
        return 312 if "好印象+5" in nb else 311
    if "3ターンごとに" in nb and "好印象消費2" in nb:
        return 146 if ("100%" in nb or "230%" in nb) else 145
    if "3ターンごとに" in nb and "好印象の100%分元気増加" in nb:
        return 113 if "やる気+3" in nb else 112

    # Remaining-turns / final-turn Genki->Score items (#153 vs #26 vs #8)
    if "残り2ターン以内のターン開始時" in nb and "元気の" in nb and "分パラメータ上昇" in nb:
        if "80%" in nb:
            return 481
        if "65%" in nb:
            return 480 if "固定体力消費2" in nb else 58
        if "50%" in nb:
            return 57
    if "最終ターンのターン開始時" in nb and "元気の" in nb and "分パラメータ上昇" in nb:
        if "70%" in nb:
            return 22
        if "50%" in nb:
            return 21

    # Direct stamina decrease (#33 SSR limit 4/unlimited vs #41 R limit 2/3)
    if "直接効果で体力が減少した時" in nb and "好印象+2" in nb:
        if "レッスン内4回" in nb:
            return 93
        if "レッスン内3回" in nb:
            return 117
        if "レッスン内2回" in nb:
            return 116
        if pid_i == 41:
            return 116
        return 94

    # Direct motivation increase (#24 SSR limit 2/3 vs #6 R limit 1)
    if (
        "直接効果でやる気が増加後" in nb
        and "元気が7以上" not in nb
        and "プライド" not in nb
        and "好印象" not in nb
    ):
        if "やる気+2" in nb:
            return 17
        if "やる気+3" in nb:
            if "レッスン内3回" in nb:
                return 54
            if "レッスン内2回" in nb:
                return 53
            if pid_i == 24:
                return 53
            return 18

    # Direct goodImpressionTurns / motivation triggers (#175, #174, #171, #5 R)
    if "直接効果でやる気が2回増加時" in nb and "好印象増加量追加" in nb:
        return 539
    if "伝われ" in nb and "もう1回発動" in nb:
        return 537 if "やる気+1" in nb else 536
    if "アクティブスキルカード使用時" in nb and "アクティブスキルカード2枚を手札に移動" in nb:
        return 531 if "元気+2" in nb else 530
    if "直接効果で好印象が増加後" in nb and "好印象+" in nb:
        return 16 if "好印象+5" in nb else 15

    # Periodic / count-based triggers (#159, #108, #30, #48 vs #47)
    if "メンタルスキルカードを2回使用するごとに" in nb and "やる気が5以上" in nb:
        return 497 if ("やる気+5" in nb or "好印象+1" in nb) else 496
    if "2ターンごとに" in nb and "体力回復3" in nb and "好印象+" in nb:
        return 328 if "好印象+2" in nb else 327
    if "2ターンごとに" in nb and "元気+5" in nb and "好印象" not in nb and "好調" not in nb:
        return 86 if "レッスン内3回" in nb else 85
    if "スキルカードを3回使用するごとに" in nb and "やる気+" in nb:
        if "元気+" in nb:
            return 133 if ("元気+2" in nb or "やる気+4" in nb) else 132
        return 131 if "やる気+3" in nb else 130

    # Card-used triggers (#128, #35, #15, #87 vs #21, #55, #29)
    if "メンタルスキルカード使用後" in nb and "好印象が6以上" in nb and "元気+4" in nb:
        return 396 if "好印象+2" in nb else 395
    if "アクティブスキルカード使用後" in nb:
        if "やる気が12以上" in nb and "やる気の" in nb:
            return 99 if "340%" in nb else 98
        if "元気の" in nb and "分パラメータ上昇" in nb and "固定体力消費2" in nb:
            return 36 if "70%" in nb else 35
    if (
        "スキルカード使用後" in nb
        and "メンタルスキルカード使用後" not in nb
        and "アクティブスキルカード使用後" not in nb
    ):
        if "好印象が6以上" in nb:
            if "スキルカード使用数追加+1" in nb:
                return 48 if "好印象+5" in nb else 47
            if "やる気+2" in nb and "好印象+2" in nb:
                return 249 if "固定体力消費" in nb else 250
        if "やる気が8以上" in nb and "やる気の" in nb and "分パラメータ上昇" in nb:
            return 155 if "210%" in nb else 154
        if "やる気が3以上" in nb and ("やる気+3" in nb or "やる気+2" in nb):
            return 84 if "やる気+3" in nb else 83

    # Turn-start triggers (#50 vs #54, #62, #38, #17)
    if "ターン開始時" in nb:
        if "やる気が3以上" in nb and "好印象+3" in nb and "やる気消費1" in nb:
            if "レッスン内4回" in nb:
                return 140
            if "レッスン内3回" in nb:
                return 139
            if "レッスン内2回" in nb:
                return 153
            if "レッスン内1回" in nb:
                return 152
            if pid_i == 50:
                return 139
            return 152
        if "やる気が5以上" in nb and ("元気+6" in nb or "元気+4" in nb) and "使用数追加" not in nb:
            return 176 if "元気+6" in nb else 175
        if "好印象が6以上" in nb and ("体力回復5" in nb or "体力回復4" in nb):
            return 109 if "体力回復5" in nb else 108
        if "元気が7以上" in nb and ("やる気+6" in nb or "やる気+5" in nb):
            return 40 if "やる気+6" in nb else 39

    # End-of-turn triggers (#23, #12, #14, #28, #42, #3)
    if "ターン終了時" in nb:
        if "元気が7以上" in nb:
            if "好印象1.5倍" in nb:
                return 52 if "100%" in nb else 51
            if "好印象+5" in nb or "好印象+4" in nb:
                return 30 if "好印象+5" in nb else 29
        if "体力が50%以上" in nb and ("好印象+4" in nb or "好印象+3" in nb):
            return 34 if "好印象+4" in nb else 33
        if "好印象が10以上" in nb and "好印象の100%分パラメータ上昇" in nb:
            return 81 if "レッスン内3回" in nb else 80
        if "好印象が6以上" in nb:
            if "好印象の100%分パラメータ上昇" in nb:
                return 119 if "レッスン内3回" in nb else 118
            if "好印象+2" in nb:
                return 12 if "レッスン内3回" in nb else 11

    return None
