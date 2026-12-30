"""Long-press / Detail Modal Loadout Scanner for H.I.F 本戦 initial cards & P-items."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import difflib
from itertools import product
import json
import random
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from demo.core.db import GakumasDB
from demo.maa_bridge.base_controller import BaseController
from demo.vision.anomaly_p_item_defs import ANOMALY_KNOWN_P_ITEM_DEFS, match_anomaly_p_item_by_body
from demo.vision.live_adb_recognizer import LiveScreenRecognizer, _clean_ocr_text, detect_modal_back_button_xy
from demo.vision.logic_p_item_defs import LOGIC_KNOWN_P_ITEM_DEFS, match_logic_p_item_by_body
from demo.vision.non_pidol_p_item_defs import NON_PIDOL_KNOWN_P_ITEM_DEFS
from demo.vision.sense_p_item_defs import SENSE_KNOWN_P_ITEM_DEFS, match_sense_p_item_by_body
from demo.vision.win_ocr import get_win_ocr


KNOWN_P_ITEM_DEFS: List[Dict[str, Any]] = [
    {
        "item_id": 508,
        "name": "星々を統べる輝き",
        "aliases": ("星々を統べる輝き",),
        "plan": "logic",
        "mode": "stage",
        "source_type": "pIdol",
        "p_idol_id": 163,
        "rarity": "SSR",
        "upgraded": False,
        "upgrade_pair_id": 509,
        "description": "直接効果で好印象が4回増加毎: 2T 好印象追加発動+1 & 好印象強化+10%・固定体力消費1",
    },
    {
        "item_id": 509,
        "name": "星々を統べる輝き+",
        "aliases": ("星々を統べる輝き+", "星々を統べる輝き＋"),
        "plan": "logic",
        "mode": "stage",
        "source_type": "pIdol",
        "p_idol_id": 163,
        "rarity": "SSR",
        "upgraded": True,
        "upgrade_pair_id": 508,
        "description": "直接効果で好印象が4回増加毎: 2T 好印象追加発動+1 & 好印象強化+10%",
    },
    {
        "item_id": 390,
        "name": "最初の鳥",
        "aliases": ("最初の鳥",),
        "plan": "logic",
        "mode": "stage",
        "source_type": "pIdol",
        "p_idol_id": 126,
        "rarity": "SSR",
        "upgraded": False,
        "upgrade_pair_id": 391,
        "description": "2ターンごと、元気が30以上の場合、体力回復+1・除外にある『私を超えて（翔）』の枚数×元気の20%分パラメータ上昇",
    },
    {
        "item_id": 391,
        "name": "最初の鳥+",
        "aliases": ("最初の鳥+", "最初の鳥＋"),
        "plan": "logic",
        "mode": "stage",
        "source_type": "pIdol",
        "p_idol_id": 126,
        "rarity": "SSR",
        "upgraded": True,
        "upgrade_pair_id": 390,
        "description": "2ターンごと、元気が30以上の場合、体力回復+2・除外にある『私を超えて（翔）』の枚数×元気の25%分パラメータ上昇",
    },
    {
        "item_id": 404,
        "name": "咲季の完全食・改",
        "aliases": ("咲季の完全食・改", "咲季の完全食"),
        "plan": "logic",
        "mode": "stage",
        "source_type": "support",
        "rarity": "SSR",
        "description": "ターン内にスキルカードを2回使用時: 好印象+2(間接) & 永久好印象強化+25% (レッスン内1回)",
    },
    {
        "item_id": 429,
        "name": "H.I.F応援棒（黄）",
        "aliases": ("H.I.F応援棒", "応援棒"),
        "plan": "logic",
        "mode": "stage",
        "source_type": "produce",
        "rarity": "SSR",
        "description": "試験開始時: 山札が22枚未満なら基本スキルカードをランダム位置に補填",
    },
    {
        "item_id": 436,
        "name": "ポーチ（黄）",
        "aliases": ("花ロボ(黄)", "花ロボ（黄）", "花ロボ", "ポーチ(黄)", "ポーチ（黄）", "ポーチ"),
        "plan": "logic",
        "mode": "produce",
        "source_type": "produce",
        "rarity": "SSR",
        "description": "レッスン終了時Pドリンク獲得・以降の試験開始時 好印象/やる気上昇",
    },
    {
        "item_id": 447,
        "name": "H.I.Fワッペン",
        "aliases": ("H.I.Fワッペン", "HIFワッペン", "ワッペン"),
        "plan": "free",
        "mode": "produce",
        "source_type": "produce",
        "rarity": "SSR",
        "description": "スキルカード獲得時 スター性+10",
    },
    {
        "item_id": 61,
        "name": "美鈴からの贈り物",
        "aliases": ("美鈴からの贈り物",),
        "plan": "free",
        "mode": "produce",
        "source_type": "support",
        "rarity": "SR",
        "description": "Vo SPレッスン終了時 ランダムなスキルカードを強化",
    },
    {
        "item_id": 510,
        "name": "過激め？チョイス",
        "aliases": ("過激め?チョイス", "過激め？チョイス"),
        "plan": "logic",
        "mode": "produce",
        "source_type": "support",
        "rarity": "SSR",
        "description": "ロジックのスキルカード獲得時 ボーカル上昇+25 & ランダムなスキルカードを強化",
    },
    {
        "item_id": 487,
        "name": "素敵なお仕事",
        "aliases": ("素敵なお仕事",),
        "plan": "free",
        "mode": "produce",
        "source_type": "support",
        "rarity": "SSR",
        "description": "スキルカードチェンジ時 ビジュアル上昇+25 & 体力回復2",
    },
    {
        "item_id": 9139,
        "icon_item_id": 424,
        "name": "憧れ続けた輝き",
        "aliases": ("憧れ続けた輝き",),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 139,
        "upgraded": False,
        "upgrade_pair_id": 425,
        "description": "好調が8ターン以上の場合、好調効果のスキルカードを4回使用するごとに、絶好調1ターン・使用数+1・1ドロー・固定体力消費1（レッスン内5回）",
    },
    {
        "item_id": 9140,
        "icon_item_id": 295,
        "name": "包まれるやさしさ",
        "aliases": ("包まれるやさしさ",),
        "plan": "sense",
        "mode": "stage",
        "source_type": "support",
        "rarity": "SSR",
        "description": "【ビジュアルターンのみ】ターン開始時、好調が10ターン以上の場合、絶好調4ターン・元気+10（レッスン内1回）",
    },
    {
        "item_id": 9141,
        "icon_item_id": 239,
        "name": "ひとりだちシューズ",
        "aliases": ("ひとりだちシューズ",),
        "plan": "free",
        "mode": "stage",
        "source_type": "support",
        "rarity": "SSR",
        "description": "【ダンスターンのみ】ターン開始時、体力が50%以下の場合、最大体力の15%分体力回復（レッスン内2回）",
    },
    {
        "item_id": 9142,
        "icon_item_id": 124,
        "name": "ほっこりまんぶく",
        "aliases": ("ほっこりまんぶく", "ほっこりまんぷく"),
        "plan": "sense",
        "mode": "produce",
        "source_type": "support",
        "rarity": "SSR",
        "description": "好調効果のスキルカード獲得時、ランダムなPドリンクを獲得",
    },
    {
        "item_id": 9136,
        "icon_item_id": 416,
        "name": "夢を創るステッキ",
        "aliases": ("夢を創るステッキ",),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 136,
        "upgraded": False,
        "upgrade_pair_id": 91361,
        "description": "3ターンごとのターン終了時、元気の110%分パラメータ上昇・元気を0にする・次のターン、スキルカードを引く（レッスン内3回）",
    },
    {
        "item_id": 91361,
        "icon_item_id": 417,
        "name": "夢を創るステッキ+",
        "aliases": ("夢を創るステッキ+",),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 136,
        "upgraded": True,
        "upgrade_pair_id": 9136,
        "description": "3ターンごとのターン終了時、元気の130%分パラメータ上昇・元気を0にする・次のターン、スキルカードを2枚引く（レッスン内3回）",
    },
    {
        "item_id": 445,
        "name": "強い意志の輝き",
        "aliases": ("強い意志の輝き",),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 141,
        "upgraded": False,
        "upgrade_pair_id": 446,
        "description": "直接効果でやる気が5回増加時、元気+10（やる気効果を2倍適用）・固定体力消費1（レッスン内2回）",
    },
    {
        "item_id": 446,
        "name": "強い意志の輝き+",
        "aliases": ("強い意志の輝き+", "強い意志の輝き＋"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 141,
        "upgraded": True,
        "upgrade_pair_id": 445,
        "description": "直接効果でやる気が5回増加時、元気+15（やる気効果を2倍適用）（レッスン内2回・体力消費なし）",
    },
    {
        "item_id": 422,
        "name": "太陽を超える輝き",
        "aliases": ("太陽を超える輝き",),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 138,
        "upgraded": False,
        "upgrade_pair_id": 423,
        "description": "最終ターンのターン開始時、ステージ中に消費した元気の75%分元気増加・スキルカードを2枚引く・固定体力消費3（レッスン内1回）",
    },
    {
        "item_id": 423,
        "name": "太陽を超える輝き+",
        "aliases": ("太陽を超える輝き+", "太陽を超える輝き＋"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 138,
        "upgraded": True,
        "upgrade_pair_id": 422,
        "description": "最終ターンのターン開始時、ステージ中に消費した元気の75%分元気増加・スキルカードを2枚引く・固定体力消費1（レッスン内1回）",
    },
    {
        "item_id": 485,
        "name": "頂点の輝き",
        "aliases": ("頂点の輝き",),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 155,
        "upgraded": False,
        "upgrade_pair_id": 486,
        "description": "最終ターンのターン開始時、好印象+5・ターン追加+1・好印象-6（レッスン内2回）",
    },
    {
        "item_id": 486,
        "name": "頂点の輝き+",
        "aliases": ("頂点の輝き+", "頂点の輝き＋"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 155,
        "upgraded": True,
        "upgrade_pair_id": 485,
        "description": "最終ターンのターン開始時、好印象+5・ターン追加+1・固定体力回復1・好印象-6（レッスン内2回）",
    },
    {
        "item_id": 459,
        "name": "アイドル博士の必需品",
        "aliases": ("アイドル博士の必需品",),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 146,
        "upgraded": False,
        "upgrade_pair_id": 460,
        "description": "好印象が10以上の場合、アクティブスキルカードを2回使用するごとに、好印象+6・次のターン、スキルカードを引く（レッスン内2回）",
    },
    {
        "item_id": 460,
        "name": "アイドル博士の必需品+",
        "aliases": ("アイドル博士の必需品+", "アイドル博士の必需品＋"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 146,
        "upgraded": True,
        "upgrade_pair_id": 459,
        "description": "好印象が10以上の場合、アクティブスキルカードを2回使用するごとに、好印象+6・次のターン、スキルカードを引く（レッスン内3回）",
    },
    {
        "item_id": 386,
        "name": "みちなるシグナル",
        "aliases": ("みちなるシグナル",),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 125,
        "upgraded": False,
        "upgrade_pair_id": 387,
        "description": "レッスン開始時、元気+7・やる気+4・最大体力の80%分体力消費；以降、スキルカードコストで強化状態を消費するたびに最大体力の20%分体力回復・好印象強化+10%",
    },
    {
        "item_id": 387,
        "name": "みちなるシグナル+",
        "aliases": ("みちなるシグナル+", "みちなるシグナル＋"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 125,
        "upgraded": True,
        "upgrade_pair_id": 386,
        "description": "レッスン開始時、元気+8・やる気+5・最大体力の80%分体力消費；以降、スキルカードコストで強化状態を消費するたびに最大体力の20%分体力回復・好印象強化+10%",
    },
    {
        "item_id": 512,
        "name": "なにかが変わる予感",
        "aliases": ("なにかが変わる予感", "何かが変わる予感"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 164,
        "upgraded": False,
        "upgrade_pair_id": 513,
        "description": "レッスン開始後、メタモルフォーゼ（支度）・集中+1（レッスン内1回）",
    },
    {
        "item_id": 513,
        "name": "なにかが変わる予感+",
        "aliases": ("なにかが変わる予感+", "なにかが変わる予感＋", "何かが変わる予感+"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 164,
        "upgraded": True,
        "upgrade_pair_id": 512,
        "description": "レッスン開始後、メタモルフォーゼ（支度）・集中+1・好調1ターン（レッスン内1回）",
    },
    {
        "item_id": 514,
        "name": "お返しの髪飾り",
        "aliases": ("お返しの髪飾り",),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SR",
        "p_idol_id": 165,
        "upgraded": False,
        "upgrade_pair_id": 515,
        "description": "残り2ターン以内のターン終了時、パラメータ+3（レッスン内2回）",
    },
    {
        "item_id": 515,
        "name": "お返しの髪飾り+",
        "aliases": ("お返しの髪飾り+", "お返しの髪飾り＋"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SR",
        "p_idol_id": 165,
        "upgraded": True,
        "upgrade_pair_id": 514,
        "description": "残り2ターン以内のターン終了時、パラメータ+5（レッスン内2回）",
    },
    {
        "item_id": 518,
        "name": "従者の必需品",
        "aliases": ("従者の必需品",),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "R",
        "p_idol_id": 166,
        "upgraded": False,
        "upgrade_pair_id": 519,
        "description": "レッスン開始後、集中+2・パラメータ上昇量減少10%（2ターン）（レッスン内1回）",
    },
    {
        "item_id": 519,
        "name": "従者の必需品+",
        "aliases": ("従者の必需品+", "従者の必需品＋"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "R",
        "p_idol_id": 166,
        "upgraded": True,
        "upgrade_pair_id": 518,
        "description": "レッスン開始後、集中+3・パラメータ上昇量減少10%（2ターン）（レッスン内1回）",
    },
    {
        "item_id": 520,
        "name": "乖離する美学",
        "aliases": ("乖離する美学",),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 167,
        "upgraded": False,
        "upgrade_pair_id": 521,
        "description": "集中が13以上の場合、メンタルスキルカードを3回使用するごとに、集中+6（レッスン内3回）",
    },
    {
        "item_id": 521,
        "name": "乖離する美学+",
        "aliases": ("乖離する美学+", "乖離する美学＋"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 167,
        "upgraded": True,
        "upgrade_pair_id": 520,
        "description": "集中が13以上の場合、メンタルスキルカードを3回使用するごとに、集中+6・元気+5（レッスン内3回）",
    },
    {
        "item_id": 442,
        "name": "すべてを賭けた輝き",
        "aliases": ("すべてを賭けた輝き",),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 140,
        "upgraded": False,
        "upgrade_pair_id": 443,
        "description": "アイドル固有スキルカード使用後、体力が80%以上の場合、消費体力削減1・スキルカード使用数追加+1・固定体力消費2（レッスン内3回）",
    },
    {
        "item_id": 443,
        "name": "すべてを賭けた輝き+",
        "aliases": ("すべてを賭けた輝き+", "すべてを賭けた輝き＋"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 140,
        "upgraded": True,
        "upgrade_pair_id": 442,
        "description": "アイドル固有スキルカード使用後、体力が80%以上の場合、消費体力削減1・元気+1・スキルカード使用数追加+1・固定体力消費1（レッスン内3回）",
    },
    {
        "item_id": 475,
        "name": "夏の足音",
        "aliases": ("夏の足音",),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 151,
        "upgraded": False,
        "upgrade_pair_id": 476,
        "description": "スキルカードコストで強化状態を消費した時、集中が13以上の場合、集中+2・集中効果増加5%（1ターン）・元気+1",
    },
    {
        "item_id": 476,
        "name": "夏の足音+",
        "aliases": ("夏の足音+", "夏の足音＋"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 151,
        "upgraded": True,
        "upgrade_pair_id": 475,
        "description": "スキルカードコストで強化状態を消費した時、集中が13以上の場合、集中+3・集中効果増加5%（1ターン）・元気+1",
    },
    {
        "item_id": 346,
        "name": "届けたい想い",
        "aliases": ("届けたい想い",),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 114,
        "upgraded": False,
        "upgrade_pair_id": 347,
        "description": "残り3ターン以内のターン開始後、ランダムな山札か捨札のSSRスキルカードを手札に移動・好調の20%分集中増加・固定体力消費1（レッスン内3回）",
    },
    {
        "item_id": 347,
        "name": "届けたい想い+",
        "aliases": ("届けたい想い+", "届けたい想い＋"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 114,
        "upgraded": True,
        "upgrade_pair_id": 346,
        "description": "残り3ターン以内のターン開始後、ランダムな山札か捨札のSSRスキルカードを手札に移動・好調の30%分集中増加・固定体力消費1（レッスン内3回）",
    },
    {
        "item_id": 319,
        "name": "しゅきしゅきはーと",
        "aliases": ("しゅきしゅきはーと",),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 106,
        "upgraded": False,
        "upgrade_pair_id": 320,
        "description": "メンタルスキルカード使用後、集中が13以上の場合、元気+2・スキルカードを引く・スキルカード使用数追加+1・次のメンタルスキルカード(Lを除く)効果追加発動（レッスン内1回）",
    },
    {
        "item_id": 320,
        "name": "しゅきしゅきはーと+",
        "aliases": ("しゅきしゅきはーと+", "しゅきしゅきはーと＋"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 106,
        "upgraded": True,
        "upgrade_pair_id": 319,
        "description": "メンタルスキルカード使用後、集中が13以上の場合、元気+10・スキルカードを2枚引く・スキルカード使用数追加+1・次のメンタルスキルカード(Lを除く)効果追加発動（レッスン内1回）",
    },
    {
        "item_id": 402,
        "name": "すべてを超えた先へ",
        "aliases": ("すべてを超えた先へ",),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 130,
        "upgraded": False,
        "upgrade_pair_id": 403,
        "description": "ステージ開始時、パラメータ上昇量減少20%（4ターン）・3ターン目やる気+2＆スキルカード使用数追加+1・6ターン目好印象+4（各レッスン内1回）",
    },
    {
        "item_id": 403,
        "name": "すべてを超えた先へ+",
        "aliases": ("すべてを超えた先へ+", "すべてを超えた先へ＋"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 130,
        "upgraded": True,
        "upgrade_pair_id": 402,
        "description": "ステージ開始時、パラメータ上昇量減少20%（4ターン）・3ターン目やる気+2＆スキルカード使用数追加+1・6ターン目好印象+4＆スキルカード使用数追加+1（各レッスン内1回）",
    },
    {
        "item_id": 384,
        "name": "ひろがる未来へ",
        "aliases": ("ひろがる未来へ",),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 124,
        "upgraded": False,
        "upgrade_pair_id": 385,
        "description": "スキルカードコストで強化状態を消費した時、好調が3ターン以上の場合、集中+2・好調-1ターン・次のターン、スキルカードを引く",
    },
    {
        "item_id": 385,
        "name": "ひろがる未来へ+",
        "aliases": ("ひろがる未来へ+", "ひろがる未来へ＋"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 124,
        "upgraded": True,
        "upgrade_pair_id": 384,
        "description": "スキルカードコストで強化状態を消費した時、好調が3ターン以上の場合、集中+2・好調-1ターン・次のターン、スキルカードを2枚引く",
    },
    {
        "item_id": 393,
        "name": "知らない世界へ",
        "aliases": ("知らない世界へ",),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 127,
        "upgraded": False,
        "upgrade_pair_id": 394,
        "description": "集中効果のスキルカードを3回使用するごとに、集中+除外にあるスキルカード数の50%",
    },
    {
        "item_id": 394,
        "name": "知らない世界へ+",
        "aliases": ("知らない世界へ+", "知らない世界へ＋"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 127,
        "upgraded": True,
        "upgrade_pair_id": 393,
        "description": "集中効果のスキルカードを3回使用するごとに、集中+除外にあるスキルカード数の50%・元気+2",
    },
    {
        "item_id": 409,
        "name": "わたしたちの約束",
        "aliases": ("わたしたちの約束",),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 134,
        "upgraded": False,
        "upgrade_pair_id": 410,
        "description": "直接効果で好調が7ターン以上増加した時、集中が13以上の場合、好調が集中の75%分増加・集中半分・絶好調1ターン・元気+2",
    },
    {
        "item_id": 410,
        "name": "わたしたちの約束+",
        "aliases": ("わたしたちの約束+", "わたしたちの約束＋"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 134,
        "upgraded": True,
        "upgrade_pair_id": 409,
        "description": "直接効果で好調が7ターン以上増加した時、集中が13以上の場合、好調が集中の75%分増加・集中半分・絶好調2ターン・元気+2",
    },
    {
        "item_id": 87,
        "name": "転がり続ける元気の源",
        "aliases": ("転がり続ける元気の源",),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 31,
        "upgraded": False,
        "upgrade_pair_id": 88,
        "description": "メンタルスキルカード使用後、やる気が5以上の場合、やる気+3・スキルカード使用数追加+1（レッスン内1回）",
    },
    {
        "item_id": 88,
        "name": "転がり続ける元気の源+",
        "aliases": ("転がり続ける元気の源+", "転がり続ける元気の源＋"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 31,
        "upgraded": True,
        "upgrade_pair_id": 87,
        "description": "メンタルスキルカード使用後、やる気が5以上の場合、やる気+5・スキルカード使用数追加+1（レッスン内1回）",
    },
    {
        "item_id": 180,
        "name": "海の向こうまで",
        "aliases": ("海の向こうまで",),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 64,
        "upgraded": False,
        "upgrade_pair_id": 181,
        "description": "ターン開始後、やる気が5以上の場合、やる気1.3倍・スキルカードを引く・固定体力消費1（レッスン内3回）",
    },
    {
        "item_id": 181,
        "name": "海の向こうまで+",
        "aliases": ("海の向こうまで+", "海の向こうまで＋"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 64,
        "upgraded": True,
        "upgrade_pair_id": 180,
        "description": "ターン開始後、やる気が5以上の場合、やる気1.3倍・スキルカードを引く（レッスン内3回）",
    },
    {
        "item_id": 226,
        "name": "相手への深い愛",
        "aliases": ("相手への深い愛",),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 79,
        "upgraded": False,
        "upgrade_pair_id": 227,
        "description": "アクティブスキルカード使用時、やる気が8以上の場合、元気+2（やる気効果を2.2倍適用）・固定体力消費2（レッスン内2回）",
    },
    {
        "item_id": 227,
        "name": "相手への深い愛+",
        "aliases": ("相手への深い愛+", "相手への深い愛＋"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 79,
        "upgraded": True,
        "upgrade_pair_id": 226,
        "description": "アクティブスキルカード使用時、やる気が8以上の場合、元気+2（やる気効果を2.2倍適用）（レッスン内2回）",
    },
    {
        "item_id": 158,
        "name": "これでばっちり",
        "aliases": ("これでばっちり",),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 57,
        "upgraded": False,
        "upgrade_pair_id": 159,
        "description": "体力回復効果のスキルカード使用後、元気の50%分好印象増加させ、元気を0にする・好印象の200%分パラメータ上昇・固定体力消費5（レッスン内1回）",
    },
    {
        "item_id": 159,
        "name": "これでばっちり+",
        "aliases": ("これでばっちり+", "これでばっちり＋"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 57,
        "upgraded": True,
        "upgrade_pair_id": 158,
        "description": "体力回復効果のスキルカード使用後、元気の70%分好印象増加させ、元気を0にする・好印象の200%分パラメータ上昇・固定体力消費5（レッスン内1回）",
    },
    {
        "item_id": 356,
        "name": "ふさわしい、私",
        "aliases": ("ふさわしい、私", "ふさわしい私"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 118,
        "upgraded": False,
        "upgrade_pair_id": 357,
        "description": "直接効果でやる気が増加後、元気が7以上の場合、やる気+4・元気+1・固定体力消費2（レッスン内2回）",
    },
    {
        "item_id": 357,
        "name": "ふさわしい、私+",
        "aliases": ("ふさわしい、私+", "ふさわしい、私＋", "ふさわしい私+", "ふさわしい私＋"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 118,
        "upgraded": True,
        "upgrade_pair_id": 356,
        "description": "直接効果でやる気が増加後、元気が7以上の場合、やる気+6・元気+1・固定体力消費2（レッスン内2回）",
    },
    {
        "item_id": 378,
        "name": "だから、おいで",
        "aliases": ("だから、おいで", "だからおいで"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 122,
        "upgraded": False,
        "upgrade_pair_id": 379,
        "description": "ターン開始時、好印象が6以上の場合、好印象+10・パラメータ上昇量減少60%（2ターン）・メンタルスキルカード使用時、やる気+1（5回）（レッスン内1回）",
    },
    {
        "item_id": 379,
        "name": "だから、おいで+",
        "aliases": ("だから、おいで+", "だから、おいで＋", "だからおいで+", "だからおいで＋"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 122,
        "upgraded": True,
        "upgrade_pair_id": 378,
        "description": "ターン開始時、好印象が6以上の場合、好印象+13・パラメータ上昇量減少60%（2ターン）・メンタルスキルカード使用時、やる気+1（5回）（レッスン内1回）",
    },
    {
        "item_id": 343,
        "name": "高くジャンプ！",
        "aliases": ("高くジャンプ！", "高くジャンプ!"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 113,
        "upgraded": False,
        "upgrade_pair_id": 344,
        "description": "ターン内にスキルカードを2回使用するごとに、元気+5・好印象増加量増加+50%（1ターン）・固定体力消費1（レッスン内2回）",
    },
    {
        "item_id": 344,
        "name": "高くジャンプ！+",
        "aliases": ("高くジャンプ！+", "高くジャンプ！＋", "高くジャンプ!+", "高くジャンプ!＋"),
        "mode": "stage",
        "source_type": "pIdol",
        "rarity": "SSR",
        "p_idol_id": 113,
        "upgraded": True,
        "upgrade_pair_id": 343,
        "description": "ターン内にスキルカードを2回使用するごとに、元気+7・好印象増加量増加+50%（1ターン）（レッスン内2回）",
    },
]
KNOWN_P_ITEM_DEFS.extend(SENSE_KNOWN_P_ITEM_DEFS)
KNOWN_P_ITEM_DEFS.extend(LOGIC_KNOWN_P_ITEM_DEFS)
KNOWN_P_ITEM_DEFS.extend(ANOMALY_KNOWN_P_ITEM_DEFS)
KNOWN_P_ITEM_DEFS.extend(NON_PIDOL_KNOWN_P_ITEM_DEFS)


def _normalize_title_line(raw: str) -> str:
    txt = _clean_ocr_text(raw or "")
    txt = re.sub(r"^[\s・、。,.`'\-\d◆+]+", "", txt)
    # Only strip leading isolated ASCII noise while keeping H.I.F / +
    if txt.startswith(("H.", "HI", "SP")):
        return txt.strip()
    return txt.strip()


def match_p_item_by_text(title: str, body: str = "", *, p_idol_id: Optional[int] = None) -> Dict[str, Any]:
    """Resolve scanned P-item title & body OCR text to structured metadata."""
    clean_t = _normalize_title_line(title).replace("工", "I")
    norm_t = clean_t.replace("（", "(").replace("）", ")").replace("＋", "+")
    t_has_plus = norm_t.endswith("+")
    pid_filter = int(p_idol_id) if p_idol_id is not None else None

    def _to_meta(item_def: Dict[str, Any], *, use_canonical_name: bool = False) -> Dict[str, Any]:
        meta: Dict[str, Any] = {
            "item_id": item_def["item_id"],
            "name": item_def["name"] if use_canonical_name else (clean_t or item_def["name"]),
            "canonical_name": item_def["name"],
            "mode": item_def["mode"],
            "source_type": item_def["source_type"],
            "rarity": item_def["rarity"],
            "description": body or item_def["description"],
        }
        if "upgraded" in item_def:
            meta["upgraded"] = bool(item_def["upgraded"])
        if item_def.get("upgrade_pair_id") is not None:
            meta["upgrade_pair_id"] = int(item_def["upgrade_pair_id"])
        return meta

    # Pass 1: exact alias match (preserves + vs unupgraded distinction e.g. 夢を創るステッキ vs 夢を創るステッキ+)
    for item_def in KNOWN_P_ITEM_DEFS:
        for alias in item_def["aliases"]:
            norm_a = alias.replace("（", "(").replace("）", ")").replace("＋", "+")
            if norm_a == norm_t:
                return _to_meta(item_def)

    # Pass 2: substring match preferring same trailing '+' status and longer aliases
    sub_candidates: List[Tuple[int, int, Dict[str, Any]]] = []
    for item_def in KNOWN_P_ITEM_DEFS:
        for alias in item_def["aliases"]:
            norm_a = alias.replace("（", "(").replace("）", ")").replace("＋", "+")
            if len(norm_t) >= 2 and norm_a and (norm_a in norm_t or norm_t in norm_a):
                plus_match = 1 if (norm_a.endswith("+") == t_has_plus) else 0
                sub_candidates.append((plus_match, len(norm_a), item_def))
    if sub_candidates:
        sub_candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return _to_meta(sub_candidates[0][2])

    best_def: Optional[Dict[str, Any]] = None
    best_ratio = 0.0
    for item_def in KNOWN_P_ITEM_DEFS:
        for alias in item_def["aliases"]:
            norm_a = alias.replace("（", "(").replace("）", ")").replace("＋", "+")
            ratio = difflib.SequenceMatcher(None, norm_a, norm_t).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_def = item_def

    if best_def is not None and best_ratio >= 0.72:
        return _to_meta(best_def)

    # Body-text fallback when title OCR is garbled near viewport boundaries
    norm_body = (body or "").translate(str.maketrans("０１２３４５６７８９＋", "0123456789+"))
    body_rules = (
        (("直接効果" in norm_body and "好印象" in norm_body and "4回" in norm_body and "体力が減少" not in norm_body and any(tok in norm_body for tok in ("固定体力消費1", "体力消費1", "消費体力1", "体力-1"))), 508),
        (("直接効果" in norm_body and "好印象" in norm_body and "4回" in norm_body and "体力が減少" not in norm_body), 509),
        ((("2ターンごと" in norm_body or "偶数ターン" in norm_body) and "元気" in norm_body and "30" in norm_body and ("25%" in norm_body or "体力回復+2" in norm_body or "体力回復2" in norm_body)), 391),
        ((("2ターンごと" in norm_body or "偶数ターン" in norm_body) and "元気" in norm_body and "30" in norm_body), 390),
        (("2回使用" in body and "好印象強化" in body), 404),
        (("22枚" in body or "応援棒" in body or "補填" in body), 429),
        (("ドリンク" in body and "試験開始時" in body), 436),
        (("スター性+10" in body or ("スキルカード獲得時" in body and "スター性" in body)), 447),
        (("SPレッスン終了時" in body or "ボーカルSP" in body), 61),
        (("ロジック" in body and ("ボーカル" in body or "強化" in body)), 510),
        (("チェンジ時" in body or ("体力回復2" in body and "集中" not in body and "レッスン内" not in body)), 487),
        (("絶好調1ターン" in norm_body and "4回使用" in norm_body and ("6ターン以上" in norm_body or ("8ターン以上" not in norm_body and "固定体力消費" not in norm_body))), 425),
        (("絶好調1ターン" in norm_body and "4回使用" in norm_body), 9139),
        (("絶好調4ターン" in body and "元気+10" in body), 9140),
        (("ひとりだち" in body or ("50%以下" in body and "ダンス" in body)), 9141),
        (("好調効果のスキルカード獲得時" in body and "Pドリンク" in body), 9142),
        (("3ターンごと" in body and ("元気の130%" in body or ("元気を0" in body and "130%" in body))), 91361),
        (("3ターンごと" in body and ("元気を0" in body or "元気の110%" in body)), 9136),
        (("直接効果" in norm_body and "やる気" in norm_body and "5回" in norm_body and ("元気+15" in norm_body or "15" in norm_body)), 446),
        (("直接効果" in norm_body and "やる気" in norm_body and "5回" in norm_body), 445),
        (("最終ターン" in norm_body and "75%" in norm_body and any(tok in norm_body for tok in ("固定体力消費1", "体力消費1", "消費体力1", "体力-1"))), 423),
        (("最終ターン" in norm_body and ("75%" in norm_body or "消費した元気" in norm_body)), 422),
        (("最終ターン" in norm_body and ("ターン追加" in norm_body or "ターン+1" in norm_body) and any(tok in norm_body for tok in ("体力回復", "固定体力", "体力+1"))), 486),
        (("最終ターン" in norm_body and ("ターン追加" in norm_body or "ターン+1" in norm_body or ("好印象+5" in norm_body and "好印象-6" in norm_body))), 485),
        (("アクティブ" in norm_body and "2回使用" in norm_body and "好印象+6" in norm_body and "3回" in norm_body), 460),
        (("アクティブ" in norm_body and "2回使用" in norm_body and ("好印象+6" in norm_body or "スキルカードを引く" in norm_body)), 459),
        (("80%" in norm_body and "20%" in norm_body and ("元気+8" in norm_body or "やる気+5" in norm_body)), 387),
        (("80%" in norm_body and ("20%" in norm_body or "好印象強化" in norm_body or "強化状態を消費" in norm_body)), 386),
        (("メタモルフォーゼ" in norm_body and "好調1ターン" in norm_body), 513),
        (("メタモルフォーゼ" in norm_body), 512),
        (("残り2ターン" in norm_body and "ターン開始" not in norm_body and "パラメータ+5" in norm_body), 515),
        (("残り2ターン" in norm_body and "ターン開始" not in norm_body and "パラメータ+3" in norm_body), 514),
        (("パラメータ上昇量減少10%" in norm_body and "集中+3" in norm_body), 519),
        (("パラメータ上昇量減少10%" in norm_body and "集中+2" in norm_body), 518),
        (("メンタルスキルカード" in norm_body and "3回使用" in norm_body and "集中+6" in norm_body and "元気+5" in norm_body), 521),
        (("メンタルスキルカード" in norm_body and "3回使用" in norm_body and "集中+6" in norm_body), 520),
        (("アイドル固有" in norm_body and "80%" in norm_body and "消費体力削減" in norm_body and ("元気+1" in norm_body or "固定体力消費1" in norm_body)), 443),
        (("アイドル固有" in norm_body and "80%" in norm_body and ("消費体力削減" in norm_body or "固定体力消費2" in norm_body)), 442),
        (("強化状態" in norm_body and "13" in norm_body and "集中+3" in norm_body), 476),
        (("強化状態" in norm_body and "13" in norm_body and "集中+2" in norm_body), 475),
        (("残り3ターン" in norm_body and "SSR" in norm_body and "30%" in norm_body), 347),
        (("残り3ターン" in norm_body and "SSR" in norm_body and ("20%" in norm_body or "好調" in norm_body)), 346),
        (("メンタルスキルカード" in norm_body and "13" in norm_body and "3回使用" not in norm_body and ("元気+10" in norm_body or "2枚引く" in norm_body)), 320),
        (("メンタルスキルカード" in norm_body and "13" in norm_body and "3回使用" not in norm_body and ("元気+2" in norm_body or "2回発動" in norm_body or "追加発動" in norm_body or "使用数追加" in norm_body)), 319),
        ((("20%" in norm_body or "パラメータ上昇量減少20%" in norm_body) and "好印象+4" in norm_body and (norm_body.count("使用数追加+1") >= 2 or "好印象+4＆スキルカード使用数追加+1" in norm_body or "好印象+4・スキルカード使用数追加+1" in norm_body)), 403),
        ((("20%" in norm_body or "パラメータ上昇量減少20%" in norm_body) and "好印象+4" in norm_body and ("やる気+2" in norm_body or "3ターン" in norm_body)), 402),
        (("集中" in norm_body and "3回" in norm_body and "除外" in norm_body and "50%" in norm_body and "元気+2" in norm_body), 394),
        (("集中" in norm_body and "3回" in norm_body and "除外" in norm_body and "50%" in norm_body), 393),
        (("好調" in norm_body and ("7ターン以上" in norm_body or "7以上" in norm_body) and "集中" in norm_body and "75%" in norm_body and ("絶好調2" in norm_body or "絶好調+2" in norm_body)), 410),
        (("好調" in norm_body and ("7ターン以上" in norm_body or "7以上" in norm_body) and "集中" in norm_body and "75%" in norm_body and ("絶好調1" in norm_body or "絶好調+1" in norm_body or "半分" in norm_body)), 409),
        (("強化状態" in norm_body and "好調" in norm_body and ("3ターン以上" in norm_body or "3以上" in norm_body) and "集中+2" in norm_body and ("2枚引く" in norm_body or "カードを2枚" in norm_body)), 385),
        (("強化状態" in norm_body and "好調" in norm_body and ("3ターン以上" in norm_body or "3以上" in norm_body) and "集中+2" in norm_body), 384),
        (("メンタルスキルカード" in norm_body and "やる気" in norm_body and "5以上" in norm_body and "やる気+5" in norm_body and "2回使用" not in norm_body and "消費体力削減" not in norm_body), 88),
        (("メンタルスキルカード" in norm_body and "やる気" in norm_body and "5以上" in norm_body and "2回使用" not in norm_body and ("やる気+3" in norm_body or "使用数追加+1" in norm_body)), 87),
        (("やる気1.3倍" in norm_body and any(tok in norm_body for tok in ("固定体力消費1", "体力消費1", "消費体力1"))), 180),
        (("やる気1.3倍" in norm_body), 181),
        (("2.2倍" in norm_body and any(tok in norm_body for tok in ("固定体力消費2", "体力消費2", "消費体力2"))), 226),
        (("2.2倍" in norm_body and ("やる気" in norm_body or "アクティブ" in norm_body)), 227),
        (("体力回復効果" in norm_body and "元気を0" in norm_body and "70%" in norm_body), 159),
        (("体力回復効果" in norm_body and "元気を0" in norm_body and ("50%" in norm_body or "200%" in norm_body)), 158),
        (("やる気" in norm_body and "元気" in norm_body and "7以上" in norm_body and "ターン開始時" not in norm_body and "やる気+6" in norm_body), 357),
        (("やる気" in norm_body and "元気" in norm_body and "7以上" in norm_body and "ターン開始時" not in norm_body and ("やる気+4" in norm_body or "元気+1" in norm_body)), 356),
        (("好印象" in norm_body and ("6以上" in norm_body or "60%" in norm_body) and "好印象+13" in norm_body), 379),
        (("好印象" in norm_body and ("6以上" in norm_body or "60%" in norm_body) and "メンタルスキルカード使用後" not in norm_body and ("好印象+10" in norm_body or "パラメータ上昇量減少60%" in norm_body or "やる気+1" in norm_body)), 378),
        (("2回使用" in norm_body and "50%" in norm_body and "好印象" in norm_body and "元気+7" in norm_body), 344),
        (("2回使用" in norm_body and "50%" in norm_body and "好印象" in norm_body and ("元気+5" in norm_body or any(tok in norm_body for tok in ("固定体力消費1", "体力消費1", "消費体力1")))), 343),
    )
    for matched_cond, known_id in body_rules:
        if matched_cond:
            item_def = next(d for d in KNOWN_P_ITEM_DEFS if d["item_id"] == known_id)
            return _to_meta(item_def, use_canonical_name=True)

    sense_id = match_sense_p_item_by_body(norm_body)
    if sense_id is not None:
        item_def = next(d for d in KNOWN_P_ITEM_DEFS if d["item_id"] == sense_id)
        return _to_meta(item_def, use_canonical_name=True)

    logic_id = match_logic_p_item_by_body(norm_body, p_idol_id=pid_filter)
    if logic_id is not None:
        item_def = next(d for d in KNOWN_P_ITEM_DEFS if d["item_id"] == logic_id)
        return _to_meta(item_def, use_canonical_name=True)

    anomaly_id = match_anomaly_p_item_by_body(norm_body, p_idol_id=pid_filter)
    if anomaly_id is not None:
        item_def = next(d for d in KNOWN_P_ITEM_DEFS if d["item_id"] == anomaly_id)
        return _to_meta(item_def, use_canonical_name=True)

    is_stage = ("レッスン内" in body or "ターン" in body or "毎ターン" in body or "試験" in body) and (
        "プロデュース中" not in body
    )
    return {
        "item_id": abs(hash(clean_t)) % 90000 + 10000,
        "name": clean_t or "不明Pアイテム",
        "canonical_name": clean_t or "不明Pアイテム",
        "mode": "stage" if is_stage else "produce",
        "source_type": "support",
        "rarity": "SSR",
        "description": body,
    }


_FULLWIDTH_TRANS = str.maketrans(
    "０１２３４５６７８９＋－−％（）×：，．　",
    "0123456789+--%()x:,. ",
)

_TEXT_NUM_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("score", r"(?<!増加)パラメータ\+(\d+)"),
    ("genki", r"(?<!カード)元気\+(\d+)"),
    ("goodImpressionTurns", r"好印象\+(\d+)"),
    ("motivation", r"やる気\+(\d+)"),
    ("goodConditionTurns", r"(?<!絶)好調(\d+)ターン"),
    ("perfectConditionTurns", r"絶好調(\d+)ターン"),
    ("concentration", r"集中\+(\d+)"),
    ("halfCostTurns", r"消費体力減少(\d+)ターン"),
    ("fullPowerCharge", r"全力値\+(\d+)"),
    ("growth_score", r"パラメータ値増加\+(\d+)"),
    ("genki_per_card", r"元気増加量\+(\d+)"),
)

_TEXT_PCT_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("scoreBy_goodImpressionTurns", r"好印象の(\d+)%分パラメータ"),
    ("scoreBy_motivation", r"やる気の(\d+)%分パラメータ"),
    ("scoreBy_genki", r"元気の(\d+)%分パラメータ"),
    ("scoreBy_goodConditionTurns", r"(?<!絶)好調の(\d+)%分パラメータ"),
    ("gi_effect_buff_pct", r"好印象強化\+(\d+)%"),
)

_TYPED_COST_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("stamina", r"体力消費(\d+)"),
    ("goodImpressionTurns", r"好印象消費(\d+)"),
    ("motivation", r"やる気消費(\d+)"),
    ("concentration", r"集中消費(\d+)"),
    ("goodConditionTurns", r"(?<!絶)好調消費(\d+)"),
    ("perfectConditionTurns", r"絶好調消費(\d+)"),
    ("fullPowerCharge", r"全力値消費(\d+)"),
)

_COND_MIN_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("genki", r"元気が(\d+)"),
    ("goodImpressionTurns", r"好印象が(\d+)"),
    ("goodConditionTurns", r"(?<!絶)好調が(\d+)"),
    ("concentration", r"集中が(\d+)"),
    ("preservationTimes", r"温存になった回数が(\d+)"),
)

_DIRECT_GAIN_FIELDS = frozenset({
    "genki",
    "goodImpressionTurns",
    "motivation",
    "goodConditionTurns",
    "perfectConditionTurns",
    "concentration",
    "halfCostTurns",
    "fullPowerCharge",
})

_SCALE_IDENT_KEYS = frozenset({
    "goodImpressionTurns",
    "motivation",
    "genki",
    "goodConditionTurns",
})


def _normalize_ocr_effect_text(text: str) -> str:
    """Normalize Japanese OCR card description text for reliable customization matching."""
    if not text:
        return ""
    s = _clean_ocr_text(str(text)).translate(_FULLWIDTH_TRANS)
    s = re.sub(r"([パラメータ元気好印象好調絶好調集中やる気全力値上昇増加回数強])十(\d+)", r"\1+\2", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _extract_text_customization_features(norm_text: str) -> Dict[str, Any]:
    """Extract comparable numeric, percentage, cost, condition, and clause features from card body text."""
    nums: Dict[str, List[int]] = {k: [] for k, _ in _TEXT_NUM_PATTERNS}
    for key, pat in _TEXT_NUM_PATTERNS:
        nums[key] = [int(m.group(1)) for m in re.finditer(pat, norm_text)]

    score_vals: List[int] = []
    score_hits = 0
    for m in re.finditer(r"(?<!増加)パラメータ\+(\d+)(?:\([^)]*?(\d+)回[^)]*\))?", norm_text):
        cnt = max(1, int(m.group(2) or 1))
        score_hits += cnt
        score_vals.extend([int(m.group(1))] * cnt)
    nums["score"] = score_vals

    pcts: Dict[str, List[int]] = {}
    for key, pat in _TEXT_PCT_PATTERNS:
        pcts[key] = [int(m.group(1)) for m in re.finditer(pat, norm_text)]

    typed_costs: Dict[str, Optional[int]] = {}
    for key, pat in _TYPED_COST_PATTERNS:
        m = re.search(pat, norm_text)
        typed_costs[key] = int(m.group(1)) if m else None

    cond_mins: Dict[str, List[int]] = {}
    for key, pat in _COND_MIN_PATTERNS:
        cond_mins[key] = [int(m.group(1)) for m in re.finditer(pat, norm_text)]

    flags = {
        "has_fih": ("レッスン開始時手札に入る" in norm_text) or ("開始時手札に入る" in norm_text),
        "has_limit_1": bool(re.search(r"レッスン中\s*1\s*回", norm_text)),
        "has_extra_use": ("スキルカード使用数追加" in norm_text) or ("使用数追加+" in norm_text),
        "has_upgrade_hand": bool(
            re.search(r"手札(?!に入る)[^|]{0,18}(?<!好印象)(?<!集中)(?<!元気)(?<!やる気)強化(?!状態|済み)|レッスン中強化", norm_text)
        ),
        "has_preservation": "温存に変更" in norm_text,
        "has_strength": "強気に変更" in norm_text,
        "has_stance_lv2": ("強気2段階目" in norm_text) or ("温存2段階目" in norm_text),
        "has_hold": "保留に移動" in norm_text,
        "has_turn_add": "ターン追加" in norm_text,
        "has_top_of_deck": "山札の一番上に移動" in norm_text,
        "has_gc_mult_2": "好調効果を2倍" in norm_text,
        "has_conc_mult_3": "集中効果を3倍" in norm_text,
        "has_mot_mult_15": bool(re.search(r"やる気.*?1\.?5倍", norm_text)),
        "has_eff_text": bool(
            re.search(r"(?:パラメータ|元気|好印象|やる気|集中|好調|全力|変更|保留|除外)", norm_text)
        ),
    }
    return {
        "nums": nums,
        "score_hits": score_hits,
        "pcts": pcts,
        "typed_costs": typed_costs,
        "cond_mins": cond_mins,
        "flags": flags,
        "text_len": len(norm_text),
    }


def _extract_mul_scale(rhs: Dict[str, Any]) -> Optional[Tuple[str, int]]:
    """Return `(ident, pct_int)` if `rhs` represents `<ident> * <number>` or `<number> * <ident>`."""
    if not isinstance(rhs, dict):
        return None
    if rhs.get("type") == "identifier":
        nm = str(rhs.get("name") or "")
        if nm in _SCALE_IDENT_KEYS or nm == "cardsUsed":
            return nm, 100
        return None
    if rhs.get("type") == "binary" and rhs.get("op") == "*":
        left = rhs.get("left") or {}
        right = rhs.get("right") or {}
        if left.get("type") == "identifier" and right.get("type") == "number":
            return str(left.get("name") or ""), int(round(float(right.get("value") or 0.0) * 100))
        if right.get("type") == "identifier" and left.get("type") == "number":
            return str(right.get("name") or ""), int(round(float(left.get("value") or 0.0) * 100))
    return None


def _extract_ast_customization_features(
    parsed: Dict[str, Any],
    *,
    force_initial_hand: bool,
    limit_count: Optional[int],
    dsl_actions: str,
    customization_levels: Optional[Dict[int, int]] = None,
) -> Dict[str, Any]:
    """Project `apply_card_customizations()` output into the same feature schema as OCR card text."""
    nums: Dict[str, List[int]] = {k: [] for k, _ in _TEXT_NUM_PATTERNS}
    score_hits = 0
    pcts: Dict[str, List[int]] = {k: [] for k, _ in _TEXT_PCT_PATTERNS}
    typed_costs: Dict[str, Optional[int]] = {k: None for k, _ in _TYPED_COST_PATTERNS}
    cond_mins: Dict[str, List[int]] = {k: [] for k, _ in _COND_MIN_PATTERNS}
    flags: Dict[str, Any] = {
        "has_fih": bool(force_initial_hand),
        "has_limit_1": (limit_count == 1),
        "has_extra_use": ("cardUsesRemaining+=" in str(dsl_actions or "")),
        "has_upgrade_hand": False,
        "has_preservation": False,
        "has_strength": False,
        "has_stance_lv2": any(int(cid) in (40, 41) and int(lv or 0) > 0 for cid, lv in (customization_levels or {}).items()),
        "has_hold": False,
        "has_turn_add": False,
        "has_top_of_deck": False,
        "has_gc_mult_2": False,
        "has_conc_mult_3": False,
        "has_mot_mult_15": False,
    }

    cost_var = "cost"
    cost_amt = 0
    for cblock in parsed.get("cost") or ():
        if not isinstance(cblock, dict):
            continue
        for act in cblock.get("actions") or ():
            if not isinstance(act, dict) or act.get("type") != "assignment" or act.get("op") != "-=":
                continue
            rhs = act.get("rhs")
            if isinstance(rhs, dict) and rhs.get("type") == "number":
                lhs = str(act.get("lhs") or "cost")
                val = int(round(float(rhs.get("value") or 0)))
                cost_var = lhs
                cost_amt = max(0, val)
                if lhs in typed_costs:
                    typed_costs[lhs] = cost_amt

    def _walk_conditions(node: Any) -> None:
        if isinstance(node, list):
            for it in node:
                _walk_conditions(it)
            return
        if not isinstance(node, dict):
            return
        if node.get("type") == "comparison" and node.get("op") in (">=", ">"):
            left = node.get("left") or {}
            right = node.get("right") or {}
            if left.get("type") == "identifier" and right.get("type") == "number":
                nm = str(left.get("name") or "")
                if nm in cond_mins:
                    cond_mins[nm].append(int(round(float(right.get("value") or 0))))
        for sub_k in ("conditions", "left", "right", "operand"):
            if sub_k in node:
                _walk_conditions(node.get(sub_k))

    def _walk_actions(node: Any) -> None:
        nonlocal score_hits
        if isinstance(node, list):
            for it in node:
                _walk_actions(it)
            return
        if not isinstance(node, dict):
            return
        if "conditions" in node:
            _walk_conditions(node.get("conditions"))
        ntype = node.get("type")
        if ntype == "assignment":
            lhs = str(node.get("lhs") or "")
            op = str(node.get("op") or "")
            rhs = node.get("rhs") or {}
            if op == "+=":
                if lhs == "score":
                    if rhs.get("type") == "number":
                        nums["score"].append(int(round(float(rhs.get("value") or 0))))
                        score_hits += 1
                    else:
                        sc = _extract_mul_scale(rhs)
                        if sc and sc[0] in _SCALE_IDENT_KEYS:
                            pcts[f"scoreBy_{sc[0]}"].append(sc[1])
                elif lhs in _DIRECT_GAIN_FIELDS:
                    if rhs.get("type") == "number":
                        iv = int(round(float(rhs.get("value") or 0)))
                        if iv > 0:
                            nums[lhs].append(iv)
                    elif lhs == "genki" and rhs.get("type") == "binary":
                        # Handle `12*cardsUsed+2` style scaling (#102 おっきなおにぎり+)
                        for side in (rhs.get("left"), rhs.get("right")):
                            sc = _extract_mul_scale(side) if isinstance(side, dict) else None
                            if sc and sc[0] == "cardsUsed":
                                nums["genki_per_card"].append(max(1, sc[1] // 100))
                elif lhs == "g.score" and rhs.get("type") == "number":
                    nums["growth_score"].append(int(round(float(rhs.get("value") or 0))))
                elif lhs == "cardUsesRemaining" and rhs.get("type") == "number" and float(rhs.get("value") or 0) > 0:
                    flags["has_extra_use"] = True
                elif lhs == "turnsRemaining" and rhs.get("type") == "number" and float(rhs.get("value") or 0) > 0:
                    flags["has_turn_add"] = True
            elif op == "=" and rhs.get("type") == "number":
                fval = float(rhs.get("value") or 0.0)
                if lhs == "goodConditionTurnsMultiplier" and int(round(fval)) == 2:
                    flags["has_gc_mult_2"] = True
                elif lhs == "concentrationMultiplier" and int(round(fval)) == 3:
                    flags["has_conc_mult_3"] = True
                elif lhs == "motivationMultiplier" and abs(fval - 1.5) < 1e-6:
                    flags["has_mot_mult_15"] = True
        elif ntype == "call":
            cname = str(node.get("name") or "")
            args = node.get("args") or []
            if cname == "upgradeHand":
                flags["has_upgrade_hand"] = True
            elif cname in ("holdSelected", "holdRandom"):
                flags["has_hold"] = True
            elif cname in ("moveRandomToTopOfDeck", "moveSelectedToTopOfDeck"):
                flags["has_top_of_deck"] = True
            elif cname == "setStance" and args:
                st = str((args[0] or {}).get("name") or "")
                if st == "preservation":
                    flags["has_preservation"] = True
                elif st == "strength":
                    flags["has_strength"] = True
            elif cname == "setGoodImpressionTurnsEffectBuff" and args:
                a0 = args[0] or {}
                if a0.get("type") == "number":
                    pcts["gi_effect_buff_pct"].append(int(round(float(a0.get("value") or 0.0) * 100)))
        elif ntype == "identifier":
            if str(node.get("name") or "") == "upgradeHand":
                flags["has_upgrade_hand"] = True

        for sub_k in ("actions", "effects"):
            if sub_k in node:
                _walk_actions(node.get(sub_k))

    _walk_conditions(parsed.get("conditions") or ())
    _walk_actions(parsed.get("actions") or ())
    _walk_actions(parsed.get("effects") or ())

    return {
        "nums": nums,
        "score_hits": score_hits,
        "pcts": pcts,
        "typed_costs": typed_costs,
        "cond_mins": cond_mins,
        "flags": flags,
        "cost_var": cost_var,
        "cost_amt": cost_amt,
    }


def _score_customization_candidate(
    *,
    combo: Dict[int, int],
    cand: Dict[str, Any],
    base: Dict[str, Any],
    obs: Dict[str, Any],
    observed_cost: Optional[int],
    valid_candidate_costs: set[int],
    badge_detected: bool,
    badge_count: Optional[int],
    has_customization_marker: bool,
) -> Optional[float]:
    """Score how well a candidate customization combo explains OCR text & icon visuals vs baseline."""
    has_visual_evidence = bool(badge_detected or has_customization_marker)
    total_lv = sum(combo.values())
    if total_lv > 3:
        return None
    if total_lv == 0:
        return 0.0

    # Without an icon badge / customization marker, disallow silent/memory-ambiguous flags (#29/#36/#37/#38)
    if not has_visual_evidence and any(cid in (29, 36, 37, 38) for cid in combo):
        return None

    score = 0.0
    strong_text_evidence = 0

    # 1. Flat numeric fields & score hit count (#4 パラメータ上昇回数+ etc.)
    for key in cand["nums"]:
        b_vals = base["nums"][key]
        c_vals = cand["nums"][key]
        if Counter(c_vals) == Counter(b_vals):
            continue
        o_vals = obs["nums"][key]
        if not o_vals and not b_vals and len(c_vals) == 1:
            # New numeric line added by customization, missing from OCR
            score -= 3.5
            continue
        b_ctr = Counter(b_vals)
        c_ctr = Counter(c_vals)
        o_ctr = Counter(o_vals)
        added_vals = list((c_ctr - b_ctr).elements())
        removed_vals = list((b_ctr - c_ctr).elements())
        if Counter(o_vals) == c_ctr:
            score += 5.0
            strong_text_evidence += 1
        elif added_vals and all(o_ctr[v] >= c_ctr[v] for v in set(added_vals)):
            score += 4.0 + (1.0 if all(o_ctr[v] < b_ctr[v] for v in set(removed_vals)) else 0.0)
            strong_text_evidence += 1
        elif c_vals and o_vals and max(c_vals) in o_vals and max(c_vals) not in b_vals:
            # Handle #4 + #64 where AST mutates first copy [12, 9] while game renders `パラメータ+12(2回)`
            score += 4.5
            strong_text_evidence += 1
        elif removed_vals and all(o_ctr[v] >= b_ctr[v] for v in set(removed_vals)):
            score -= 4.5
        else:
            score -= 2.5

    if cand["score_hits"] != base["score_hits"] and obs["score_hits"]:
        if obs["score_hits"] >= cand["score_hits"]:
            score += 4.0
            strong_text_evidence += 1
        elif obs["score_hits"] <= base["score_hits"]:
            score -= 4.5

    # 2. Percentage scaling fields
    for key in cand["pcts"]:
        b_vals = base["pcts"][key]
        c_vals = cand["pcts"][key]
        if Counter(c_vals) == Counter(b_vals):
            continue
        o_vals = obs["pcts"][key]
        b_ctr, c_ctr, o_ctr = Counter(b_vals), Counter(c_vals), Counter(o_vals)
        added_vals = list((c_ctr - b_ctr).elements())
        if added_vals and all(o_ctr[v] >= c_ctr[v] for v in set(added_vals)):
            score += 4.5 + (0.8 if all(v not in o_vals for v in (b_ctr - c_ctr)) else 0.0)
            strong_text_evidence += 1
        elif added_vals and all(o_ctr[v] >= 1 for v in set(added_vals)) and all(v not in b_vals for v in set(added_vals)):
            # Partial OCR capture of multi-clause scaled card (e.g. #427 キセキの魔法+ showing one 660% clause)
            score += 4.5 + (0.5 if all(v not in o_vals for v in (b_ctr - c_ctr)) else 0.0)
            strong_text_evidence += 1
        else:
            score -= 4.5

    # 3. Typed cost reductions (#30..#35, #104)
    for t_key in cand["typed_costs"]:
        b_cost = base["typed_costs"][t_key]
        c_cost = cand["typed_costs"][t_key]
        if b_cost == c_cost:
            continue
        o_cost = obs["typed_costs"][t_key]
        if c_cost == 0:
            if o_cost == 0 or (o_cost is None and obs["text_len"] >= 12):
                score += 4.5
                strong_text_evidence += 1
            elif o_cost == b_cost:
                score -= 4.5
        else:
            if o_cost == c_cost:
                score += 4.5
                strong_text_evidence += 1
            elif o_cost == b_cost:
                score -= 4.5

    # 4. Condition minimum threshold changes (#85, #87, #88, #97, #100, #101, #105)
    for k in cand["cond_mins"]:
        b_vals = base["cond_mins"][k]
        c_vals = cand["cond_mins"][k]
        if Counter(c_vals) == Counter(b_vals):
            continue
        o_vals = obs["cond_mins"][k]
        added_vals = list((Counter(c_vals) - Counter(b_vals)).elements())
        if added_vals and all(v in o_vals for v in added_vals):
            score += 4.5
            strong_text_evidence += 1
        elif b_vals and any(v in o_vals for v in b_vals):
            score -= 4.5

    # 5. Added/changed clause flags
    clause_flags = (
        "has_upgrade_hand",
        "has_preservation",
        "has_strength",
        "has_stance_lv2",
        "has_hold",
        "has_turn_add",
        "has_top_of_deck",
        "has_gc_mult_2",
        "has_conc_mult_3",
        "has_mot_mult_15",
    )
    for fk in clause_flags:
        if cand["flags"][fk] and not base["flags"][fk]:
            if obs["flags"][fk]:
                score += 4.2
                strong_text_evidence += 1
            else:
                score -= 4.5

    # 6. Memory-sensitive flags (#36 force_initial_hand, #37 limit remove, #38 cardUsesRemaining+=1)
    if cand["flags"]["has_fih"] and not base["flags"]["has_fih"]:
        if obs["flags"]["has_fih"]:
            score += 3.0
        else:
            score -= 5.0
    if cand["flags"]["has_extra_use"] and not base["flags"]["has_extra_use"]:
        if obs["flags"]["has_extra_use"]:
            score += 3.0
        else:
            score -= 5.0
    if base["flags"]["has_limit_1"] and not cand["flags"]["has_limit_1"]:
        has_substantive_body = obs["flags"]["has_eff_text"] and obs["text_len"] >= 18
        if has_substantive_body and not obs["flags"]["has_limit_1"]:
            score += 3.0
        else:
            score -= 5.0

    # 7. Standard cost reduction (#29 g.cost+=2)
    if 29 in combo:
        if observed_cost is not None and observed_cost in valid_candidate_costs:
            if observed_cost == cand["cost_amt"]:
                score += 4.2
            else:
                score -= 4.5
        elif observed_cost is not None and base["cost_amt"] != cand["cost_amt"]:
            pass

    if not has_visual_evidence:
        if strong_text_evidence == 0 or score < 3.5:
            return None

    if has_visual_evidence and badge_count in (1, 2, 3):
        if total_lv == badge_count:
            score += 2.5
        elif total_lv > badge_count:
            score -= 3.5
        else:
            score -= 1.5

    return score


def infer_card_customizations_from_scan(
    db: GakumasDB,
    card_row: Dict[str, Any],
    body_txt: str,
    *,
    badge_detected: bool = False,
    badge_count: Optional[int] = None,
    observed_cost: Optional[int] = None,
    has_customization_marker: bool = False,
) -> Dict[str, Any]:
    """Infer specific card customization IDs and levels from left-icon badge + OCR effect text."""
    raw_avail = card_row.get("available_customization_ids_json")
    try:
        avail_ids = [int(x) for x in json.loads(raw_avail or "[]") if int(x) > 0]
    except Exception:
        avail_ids = []
    if not avail_ids:
        return {}

    cust_rows: Dict[int, Dict[str, Any]] = {}
    ranges: List[List[int]] = []
    for cid in avail_ids:
        crow = db.get_customization_by_id(cid)
        if crow is None:
            continue
        cust_rows[cid] = crow
        max_lv = max(1, min(3, int(crow.get("max_level") or 1)))
        ranges.append(list(range(max_lv + 1)))
    if not ranges:
        return {}

    from demo.sim.battle_simulator import apply_card_customizations

    raw_parsed = json.loads(card_row.get("parsed_effects_json") or "{}")
    base_fih = bool(card_row.get("force_initial_hand"))
    base_lim = int(card_row["limit_count"]) if card_row.get("limit_count") is not None else None
    base_dsl = str(card_row.get("dsl_actions") or "")

    base_feat = _extract_ast_customization_features(
        raw_parsed,
        force_initial_hand=base_fih,
        limit_count=base_lim,
        dsl_actions=base_dsl,
        customization_levels={},
    )
    norm_text = _normalize_ocr_effect_text(body_txt)
    obs_feat = _extract_text_customization_features(norm_text)

    ordered_cids = [cid for cid in avail_ids if cid in cust_rows]
    candidates: List[Tuple[Dict[int, int], Dict[str, Any]]] = []
    valid_costs: set[int] = set()
    for lvs in product(*ranges):
        if sum(lvs) > 3:
            continue
        combo = {ordered_cids[i]: lvs[i] for i in range(len(ordered_cids)) if lvs[i] > 0}
        if not combo:
            c_feat = base_feat
        else:
            p_cand, c_fih, c_lim, c_dsl = apply_card_customizations(
                raw_parsed,
                force_initial_hand=base_fih,
                limit_count=base_lim,
                dsl_actions=base_dsl,
                db=db,
                customization_levels=combo,
            )
            c_feat = _extract_ast_customization_features(
                p_cand,
                force_initial_hand=c_fih,
                limit_count=c_lim,
                dsl_actions=c_dsl,
                customization_levels=combo,
            )
        if c_feat["cost_var"] == "cost":
            valid_costs.add(int(c_feat["cost_amt"]))
        candidates.append((combo, c_feat))

    has_visual_evidence = bool(badge_detected or has_customization_marker)
    best_combo: Dict[int, int] = {}
    best_key: Tuple[float, int, int] = (0.0, 0, 0)
    for combo, c_feat in candidates:
        if not combo:
            continue
        sc = _score_customization_candidate(
            combo=combo,
            cand=c_feat,
            base=base_feat,
            obs=obs_feat,
            observed_cost=observed_cost,
            valid_candidate_costs=valid_costs,
            badge_detected=badge_detected,
            badge_count=badge_count,
            has_customization_marker=has_customization_marker,
        )
        if sc is None:
            continue
        if sc < (-1.0 if has_visual_evidence else 3.5):
            continue
        if not has_visual_evidence and sc <= 0.0:
            continue
        # Prefer highest match score; break ties by preferring fewer total levels (parsimony), then deterministic IDs
        key = (round(sc, 4), -sum(combo.values()), -sum(combo.keys()))
        if key > best_key or not best_combo:
            best_key = key
            best_combo = combo

    if not best_combo:
        return {}
    return {"levels": {str(k): int(v) for k, v in sorted(best_combo.items())}}


@dataclass
class LoadoutScanResult:
    """Complete scanned initial loadout extracted from the character/memory detail screen."""

    p_idol_id: Optional[int] = None
    idol_name: str = ""
    title: str = ""
    plan: str = "logic"
    recommended_effect: Optional[str] = None
    idol_stats: Dict[str, int] = field(default_factory=lambda: {"vocal": 180, "dance": 160, "visual": 150})
    deck_card_ids: List[int] = field(default_factory=list)
    card_names: List[str] = field(default_factory=list)
    p_items: List[Dict[str, Any]] = field(default_factory=list)
    card_memory_hooks: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    card_customizations: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    screenshots_scanned: int = 0


class HifLoadoutScanner:
    """Scans the long-press / 詳細 loadout modal for P-idol, P-items, and full initial deck."""

    def __init__(self, db: Optional[GakumasDB] = None, plan: str = "logic"):
        self._owns_db = db is None
        self.db = db or GakumasDB("gakumas_library.db")
        self.ocr = get_win_ocr("ja")
        self.reco = LiveScreenRecognizer(db=self.db, plan=(plan or "logic").lower(), scenario_id="hif_honsen")

    def close(self) -> None:
        if self._owns_db:
            self.db.close()

    @staticmethod
    def _detect_back_button_xy(frame: np.ndarray) -> Tuple[int, int]:
        """Return bottom-left '<<' back button coordinates (handling 3-icon vs 1-icon pills)."""
        return detect_modal_back_button_xy(frame)

    @staticmethod
    def _estimate_scroll_delta(prev_vp: np.ndarray, cur_vp: np.ndarray) -> Tuple[int, float]:
        """Estimate vertical pixel scroll delta between adjacent list viewport captures."""
        h, w = prev_vp.shape[:2]
        x1, x2 = int(w * 0.05), int(w * 0.90)
        prev_gray = cv2.cvtColor(prev_vp[:, x1:x2], cv2.COLOR_RGB2GRAY)
        cur_gray = cv2.cvtColor(cur_vp[:, x1:x2], cv2.COLOR_RGB2GRAY)

        best_corr = -1.0
        best_dy = 0

        # Forward candidates: lower strips from prev_vp located inside cur_vp
        for f1, f2 in ((0.68, 0.85), (0.50, 0.68), (0.34, 0.52)):
            t_y1, t_y2 = int(h * f1), int(h * f2)
            if t_y2 - t_y1 < 64:
                continue
            tmpl = prev_gray[t_y1:t_y2, :]
            if float(tmpl.std()) < 4.0 or cur_gray.shape[0] <= tmpl.shape[0]:
                continue
            res = cv2.matchTemplate(cur_gray, tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            cand_dy = t_y1 - int(max_loc[1])
            if cand_dy >= -8 and float(max_val) > best_corr:
                best_corr = float(max_val)
                best_dy = cand_dy

        # Reverse candidate: top strip of cur_vp located inside prev_vp (handles large downward scrolls)
        for f1, f2 in ((0.03, 0.21), (0.16, 0.34)):
            t_y1, t_y2 = int(h * f1), int(h * f2)
            if t_y2 - t_y1 < 64:
                continue
            tmpl = cur_gray[t_y1:t_y2, :]
            if float(tmpl.std()) < 4.0 or prev_gray.shape[0] <= tmpl.shape[0]:
                continue
            res = cv2.matchTemplate(prev_gray, tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            cand_dy = int(max_loc[1]) - t_y1
            if cand_dy >= -8 and float(max_val) > best_corr:
                best_corr = float(max_val)
                best_dy = cand_dy

        if best_corr < 0.0:
            return 0, 0.0
        return best_dy, best_corr

    @staticmethod
    def _estimate_stitch_scroll_delta(prev_vp: np.ndarray, cur_vp: np.ndarray) -> Tuple[int, float, float]:
        """Estimate vertical pixel scroll delta `(dy, corr, mae)` between adjacent detail-list viewports.

        Masks out the bottom-right floating list-toggle button (`x > 0.81*w` or `y > 0.80*h`) and the
        right-edge scrollbar so candidate shifts are verified across the clean full overlap band.
        """
        h, w = prev_vp.shape[:2]
        x1, x2 = int(w * 0.05), int(w * 0.81)
        y_safe = int(h * 0.80)
        if x2 - x1 < 40 or y_safe < 140:
            dy_fb, corr_fb = HifLoadoutScanner._estimate_scroll_delta(prev_vp, cur_vp)
            return dy_fb, corr_fb, 999.0

        prev_g = cv2.cvtColor(prev_vp[:y_safe, x1:x2], cv2.COLOR_RGB2GRAY)
        cur_g = cv2.cvtColor(cur_vp[:y_safe, x1:x2], cv2.COLOR_RGB2GRAY)

        cand_dys: set[int] = set()
        for f1, f2 in ((0.60, 0.85), (0.45, 0.70), (0.30, 0.55)):
            ty1, ty2 = int(y_safe * f1), int(y_safe * f2)
            tmpl = prev_g[ty1:ty2, :]
            if tmpl.shape[0] < 64 or float(tmpl.std()) < 4.0 or cur_g.shape[0] <= tmpl.shape[0]:
                continue
            res = cv2.matchTemplate(cur_g, tmpl, cv2.TM_CCOEFF_NORMED)
            _, _max_v, _, max_loc = cv2.minMaxLoc(res)
            dy = ty1 - int(max_loc[1])
            if -8 <= dy <= int(h * 0.75):
                cand_dys.add(dy)
        for f1, f2 in ((0.04, 0.28), (0.18, 0.42)):
            ty1, ty2 = int(y_safe * f1), int(y_safe * f2)
            tmpl = cur_g[ty1:ty2, :]
            if tmpl.shape[0] < 64 or float(tmpl.std()) < 4.0 or prev_g.shape[0] <= tmpl.shape[0]:
                continue
            res = cv2.matchTemplate(prev_g, tmpl, cv2.TM_CCOEFF_NORMED)
            _, _max_v, _, max_loc = cv2.minMaxLoc(res)
            dy = int(max_loc[1]) - ty1
            if -8 <= dy <= int(h * 0.75):
                cand_dys.add(dy)

        best_score = -1e9
        best_dy = 0
        best_corr = 0.0
        best_mae = 999.0
        min_ov_h = max(80, int(y_safe * 0.15))
        for dy in cand_dys:
            ov_top = max(20, dy)
            ov_bot = min(y_safe, y_safe + dy)
            if ov_bot - ov_top < min_ov_h:
                continue
            a = prev_g[ov_top:ov_bot, :].astype(np.float32)
            b = cur_g[ov_top - dy : ov_bot - dy, :].astype(np.float32)
            mae = float(np.mean(np.abs(a - b)))
            a0 = a - a.mean()
            b0 = b - b.mean()
            denom = float(np.sqrt((a0 * a0).sum() * (b0 * b0).sum())) + 1e-6
            corr = float((a0 * b0).sum() / denom)
            score = corr - mae / 60.0
            if score > best_score:
                best_score = score
                best_dy = dy
                best_corr = corr
                best_mae = mae
        return best_dy, best_corr, best_mae

    @classmethod
    def _stitch_detail_viewports(
        cls,
        frames: Sequence[np.ndarray],
    ) -> Tuple[Optional[np.ndarray], int, bool]:
        """Stitch scrolled detail-modal viewports into one seamless ghost-free vertical long image.

        Returns `(canvas_rgb, viewport_height, stitch_clean)`. Overwriting each subsequent frame
        starting from `safe_top` erases the previous frame's bottom-right floating `目` button.
        """
        if not frames:
            return None, 0, False
        h0, w0 = frames[0].shape[:2]
        if h0 < 400 or w0 < 240:
            return None, 0, False
        y_top, y_bot = int(h0 * 0.254), int(h0 * 0.858)
        h_vp = y_bot - y_top
        if h_vp < 200:
            return None, 0, False
        safe_top = max(12, int(h_vp * 0.020))

        vps: List[np.ndarray] = []
        for fr in frames:
            if fr.shape[:2] != (h0, w0):
                return None, h_vp, False
            vps.append(fr[y_top:y_bot, :])

        offsets: List[int] = [0]
        kept_indices: List[int] = [0]
        stitch_clean = True

        for i in range(1, len(vps)):
            prev_vp = vps[kept_indices[-1]]
            cur_vp = vps[i]
            dy, corr, mae = cls._estimate_stitch_scroll_delta(prev_vp, cur_vp)
            if dy > 4 and corr >= 0.78 and mae <= 16.0:
                offsets.append(offsets[-1] + int(dy))
                kept_indices.append(i)
            elif abs(dy) <= 6 and corr >= 0.85 and mae <= 12.0:
                # Bottom-of-list stagnant duplicate frame — safely skip
                continue
            else:
                diff_vp = float(np.mean(np.abs(cur_vp.astype(np.float32) - prev_vp.astype(np.float32))))
                if diff_vp <= 8.0:
                    continue
                stitch_clean = False
                break

        if not stitch_clean:
            return None, h_vp, False

        total_h = offsets[-1] + h_vp
        canvas = np.full((total_h, w0, 3), 255, dtype=np.uint8)
        canvas[0:h_vp, :] = vps[kept_indices[0]]
        for idx_pos in range(1, len(kept_indices)):
            vp = vps[kept_indices[idx_pos]]
            y0 = offsets[idx_pos]
            canvas[y0 + safe_top : y0 + h_vp, :] = vp[safe_top:h_vp, :]
        return canvas, h_vp, True

    @staticmethod
    def _segment_stitched_card_boxes(stitched: np.ndarray, h_vp: int) -> List[Tuple[int, int]]:
        """Detect every rounded gray-bordered card/P-item box `(y1, y2)` in a stitched long image.

        Uses the continuous left & right vertical side borders (`x ~ 0.034..0.054*W` and
        `x ~ 0.944..0.964*W`), immune to internal title/body divider lines and tolerant of the
        bottom-right floating `目` button on the very last frame.
        """
        H, W = stitched.shape[:2]
        if H < 160 or W < 240:
            return []
        lx1, lx2 = int(W * 0.034), int(W * 0.054)
        rx1, rx2 = int(W * 0.944), int(W * 0.964)
        if lx2 <= lx1 or rx2 <= rx1:
            return []

        def _is_neutral_border(patch: np.ndarray) -> np.ndarray:
            r = patch[:, :, 0].astype(np.int16)
            g = patch[:, :, 1].astype(np.int16)
            b = patch[:, :, 2].astype(np.int16)
            return (
                (np.minimum(np.minimum(r, g), b) >= 140)
                & (np.maximum(np.maximum(r, g), b) <= 232)
                & (np.abs(r - g) <= 16)
                & (np.abs(g - b) <= 16)
            ).any(axis=1)

        left_ok = _is_neutral_border(stitched[:, lx1:lx2])
        right_ok = _is_neutral_border(stitched[:, rx1:rx2])
        # In the final bottom band where the last frame's floating '目' pill sits on the right edge,
        # trust the unoccluded left vertical border if the right border is occluded by white pill fill.
        bottom_float_start = max(0, H - max(180, int(h_vp * 0.25)))
        if bottom_float_start < H:
            right_ok = right_ok.copy()
            right_ok[bottom_float_start:] = right_ok[bottom_float_start:] | (
                stitched[bottom_float_start:, rx1:rx2].min(axis=2).mean(axis=1) > 235
            )
        in_box_row = left_ok & right_ok

        min_box_h = max(100, int(h_vp * 0.155))
        min_bottom_box_h = max(46, int(h_vp * 0.050))
        pad_y = max(5, int(h_vp * 0.008))
        boxes: List[Tuple[int, int]] = []
        y = 0
        while y < H:
            if in_box_row[y]:
                s = y
                while y < H and (in_box_row[y] or any(in_box_row[y : min(H, y + 5)])):
                    y += 1
                e = y
                y1 = max(0, s - pad_y)
                y2 = min(H, e + pad_y)
                req_h = min_bottom_box_h if e >= H - 4 else min_box_h
                if (y2 - y1) >= req_h:
                    boxes.append((y1, y2))
            else:
                y += 1
        return boxes

    @staticmethod
    def _postprocess_p_items(
        parsed_p_items: List[Dict[str, Any]],
        resolved_pid: Optional[int],
    ) -> List[Dict[str, Any]]:
        """Deduplicate upgrade-paired P-items, enforce single pIdol item, and strip synthetic OCR fragments."""
        if not parsed_p_items:
            return []
        seen_ids = {int(it.get("item_id") or 0) for it in parsed_p_items if it.get("item_id")}
        dedup_items: List[Dict[str, Any]] = []
        for it in parsed_p_items:
            iid = int(it.get("item_id") or 0)
            pair_id = int(it.get("upgrade_pair_id") or 0)
            if pair_id and pair_id in seen_ids and not bool(it.get("upgraded")):
                continue
            if any(int(prev.get("item_id") or 0) == iid and iid > 0 for prev in dedup_items):
                continue
            dedup_items.append(it)
        pidol_items = [it for it in dedup_items if str(it.get("source_type") or "") == "pIdol"]
        if len(pidol_items) > 1:
            best_pidol = max(
                pidol_items,
                key=lambda x: (
                    1 if (resolved_pid is not None and x.get("p_idol_id") == resolved_pid) else 0,
                    1 if bool(x.get("upgraded")) else 0,
                    int(x.get("item_id") or 0),
                ),
            )
            dedup_items = [
                it for it in dedup_items
                if str(it.get("source_type") or "") != "pIdol" or it is best_pidol
            ]
        real_desc_blob = " ".join(
            str(it.get("description") or it.get("name") or "")
            for it in dedup_items
            if 0 < int(it.get("item_id") or 0) < 10000
        )
        cleaned_items: List[Dict[str, Any]] = []
        for it in dedup_items:
            iid = int(it.get("item_id") or 0)
            if iid >= 10000:
                nm_s = str(it.get("name") or "").strip()
                if not nm_s or len(nm_s) <= 2 or nm_s[0] in ("~", "〜", "～", "十", "+", "＋", "・", "◆", "◇", "、", "。"):
                    continue
                if nm_s in real_desc_blob:
                    continue
            cleaned_items.append(it)
        return cleaned_items

    @staticmethod
    def _find_left_icon_spans(vp: np.ndarray, w: int) -> List[Tuple[int, int]]:
        """Segment card / P-item thumbnails along the left margin of a detail list viewport."""
        icon_band = vp[:, int(w * 0.068) : int(w * 0.245)]
        if icon_band.size == 0:
            return []
        row_nw = (icon_band.min(axis=2) < 232).mean(axis=1)
        non_white_rows = row_nw > 0.25
        raw_spans: List[Tuple[int, int]] = []
        r = 0
        n = len(non_white_rows)
        while r < n:
            if non_white_rows[r]:
                s = r
                while r < n and (
                    non_white_rows[r] or any(non_white_rows[r : min(n, r + 10)])
                ):
                    r += 1
                if r - s >= 35:
                    raw_spans.append((s, r))
            r += 1
        max_icon_h = max(158, int(vp.shape[0] * 0.168))
        spans: List[Tuple[int, int]] = []
        stack = list(raw_spans)
        while stack:
            s, r = stack.pop(0)
            if (r - s) > max_icon_h:
                mid_lo = s + int((r - s) * 0.30)
                mid_hi = s + int((r - s) * 0.70)
                if mid_hi > mid_lo:
                    cut = mid_lo + int(np.argmin(row_nw[mid_lo : mid_hi + 1]))
                    if cut - s >= 35 and r - cut >= 35:
                        stack.insert(0, (cut + 1, r))
                        stack.insert(0, (s, cut))
                        continue
            spans.append((s, r))
        return spans

    def _ocr_stat_int(self, crop: np.ndarray) -> Optional[int]:
        """Read a single 2-4 digit stat number from an upscaled crop using English/digit OCR."""
        if crop.size == 0:
            return None
        up = cv2.resize(crop, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        res = self.reco.en_ocr.recognize_array(up)
        txt = _clean_ocr_text(res.get("text", ""))
        nums = [int(x) for x in re.findall(r"\d{2,4}", txt) if 50 <= int(x) <= 3200]
        if nums:
            return nums[-1]
        res_ja = self.ocr.recognize_array(up)
        txt_ja = _clean_ocr_text(res_ja.get("text", ""))
        nums_ja = [int(x) for x in re.findall(r"\d{2,4}", txt_ja) if 50 <= int(x) <= 3200]
        return nums_ja[-1] if nums_ja else None

    def _detect_icon_customization_badge(self, icon_patch: np.ndarray) -> Tuple[bool, Optional[int]]:
        """Detect bright-green circular customization badge (1)/(2)/(3) on a detail-list card icon."""
        if icon_patch is None or icon_patch.size == 0:
            return False, 0
        ih, iw = icon_patch.shape[:2]
        if ih < 30 or iw < 30:
            return False, 0
        roi = icon_patch[int(ih * 0.50) : int(ih * 0.92), int(iw * 0.28) : int(iw * 0.72)]
        if roi.size == 0:
            return False, 0
        r = roi[:, :, 0].astype(np.int16)
        g = roi[:, :, 1].astype(np.int16)
        b = roi[:, :, 2].astype(np.int16)
        gm = (g >= 115) & ((g - r) >= 55) & ((g - b) >= 40) & (r < 105) & (b < 115)
        roi_area = max(1, roi.shape[0] * roi.shape[1])
        min_px = max(20, int(roi_area * 0.015))
        if int(gm.sum()) < min_px:
            return False, 0

        num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(gm.astype(np.uint8), connectivity=8)
        best_bbox: Optional[Tuple[int, int, int, int, int]] = None
        rh, rw = roi.shape[:2]
        for lbl in range(1, num_labels):
            bx, by, bw, bh, area = [int(v) for v in stats[lbl]]
            if area < min_px or bh <= 0 or bw <= 0:
                continue
            if bw > int(rw * 0.88) or bh > int(rh * 0.92):
                continue
            aspect = bw / float(bh)
            fill_ratio = area / float(bw * bh)
            if 0.50 <= aspect <= 1.85 and fill_ratio >= 0.28:
                if best_bbox is None or area > best_bbox[4]:
                    best_bbox = (bx, by, bw, bh, area)
        if best_bbox is None:
            return False, 0

        bx, by, bw, bh, _ = best_bbox
        sub = roi[by : by + bh, bx : bx + bw]
        en_ocr = getattr(self.reco, "en_ocr", None)
        if sub.size >= 9 and en_ocr is not None:
            wm = (sub[:, :, 0] > 180) & (sub[:, :, 1] > 180) & (sub[:, :, 2] > 180)
            ys_w, xs_w = np.where(wm)
            if len(xs_w) > 0:
                dsub = wm[ys_w.min() : ys_w.max() + 1, xs_w.min() : xs_w.max() + 1].astype(np.uint8) * 255
                up = cv2.resize(dsub, (max(1, dsub.shape[1] * 4), max(1, dsub.shape[0] * 4)), interpolation=cv2.INTER_CUBIC)
                _, up = cv2.threshold(up, 115, 255, cv2.THRESH_BINARY)
                inv = 255 - up
                dh, dw = inv.shape[:2]
                pad_y = 24
                fscale = max(0.75, dh / 24.0)
                (tw_p, _), _ = cv2.getTextSize("10+", cv2.FONT_HERSHEY_SIMPLEX, fscale, 4)
                (sw_p, _), _ = cv2.getTextSize("+10", cv2.FONT_HERSHEY_SIMPLEX, fscale, 4)
                x0 = 20
                dx = x0 + tw_p + 10
                sx = dx + dw + 10
                canvas = np.full((dh + pad_y * 2, sx + sw_p + 24, 3), 255, dtype=np.uint8)
                cv2.putText(canvas, "10+", (x0, pad_y + dh - 2), cv2.FONT_HERSHEY_SIMPLEX, fscale, (0, 0, 0), 4, cv2.LINE_AA)
                canvas[pad_y : pad_y + dh, dx : dx + dw] = cv2.cvtColor(inv, cv2.COLOR_GRAY2RGB)
                cv2.putText(canvas, "+10", (sx, pad_y + dh - 2), cv2.FONT_HERSHEY_SIMPLEX, fscale, (0, 0, 0), 4, cv2.LINE_AA)
                txt = str(en_ocr.recognize_array(canvas).get("text", "") or "")
                m_c = re.search(r"10\+\s*([1-3])\s*\+10", txt)
                if m_c:
                    return True, int(m_c.group(1))
        return True, None

    def _ocr_icon_cost_badge(self, icon_patch: np.ndarray) -> Optional[int]:
        """OCR the top-left Genki/Stamina cost integer from a detail-list card icon."""
        if icon_patch is None or icon_patch.size == 0:
            return None
        en_ocr = getattr(self.reco, "en_ocr", None)
        if en_ocr is None:
            return None
        ih, iw = icon_patch.shape[:2]
        if ih < 24 or iw < 24:
            return None
        cost_roi = icon_patch[0 : max(12, int(ih * 0.40)), 0 : max(12, int(iw * 0.40))]
        if cost_roi.size == 0:
            return None
        up = cv2.resize(cost_roi, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        txt = _clean_ocr_text(str(en_ocr.recognize_array(up).get("text", "") or ""))
        vals = [int(x) for x in re.findall(r"\b(\d{1,2})\b", txt) if 0 <= int(x) <= 15]
        if vals:
            return vals[0]
        wm = (cost_roi[:, :, 0] > 195) & (cost_roi[:, :, 1] > 195) & (cost_roi[:, :, 2] > 195)
        ys_w, xs_w = np.where(wm)
        if len(xs_w) > 0:
            dsub = wm[ys_w.min() : ys_w.max() + 1, xs_w.min() : xs_w.max() + 1].astype(np.uint8) * 255
            inv = 255 - cv2.resize(dsub, (max(1, dsub.shape[1] * 4), max(1, dsub.shape[0] * 4)), interpolation=cv2.INTER_CUBIC)
            canvas = np.full((inv.shape[0] + 40, inv.shape[1] + 40, 3), 255, dtype=np.uint8)
            canvas[20 : 20 + inv.shape[0], 20 : 20 + inv.shape[1]] = cv2.cvtColor(inv, cv2.COLOR_GRAY2RGB)
            txt2 = _clean_ocr_text(str(en_ocr.recognize_array(canvas).get("text", "") or ""))
            vals2 = [int(x) for x in re.findall(r"\b(\d{1,2})\b", txt2) if 0 <= int(x) <= 15]
            if vals2:
                return vals2[0]
        return None

    def _parse_header_metadata(self, frame: np.ndarray, default_plan: str) -> Dict[str, Any]:
        h, w = frame.shape[:2]
        hdr_crop = frame[int(h * 0.254) : int(h * 0.415), :]
        hdr_res = self.ocr.recognize_array(hdr_crop)
        hdr_lines = [_clean_ocr_text(l["text"]) for l in hdr_res.get("lines", []) if _clean_ocr_text(l["text"])]
        hdr_joined = " ".join(hdr_lines)
        hdr_compact = hdr_joined.replace(" ", "").replace("　", "")

        matched_pid: Optional[int] = None
        matched_title = ""
        matched_idol = ""
        matched_plan = default_plan.lower()
        matched_rec: Optional[str] = None
        best_score = (0, 0, 0)

        for pid_row in self.db.get_p_idols():
            t = _clean_ocr_text(str(pid_row.get("title") or ""))
            nm = _clean_ocr_text(str(pid_row.get("idol_name") or "")).replace(" ", "")
            has_title = bool(t and t in hdr_compact)
            has_idol = bool(nm and nm in hdr_compact)
            if not has_idol and pid_row.get("idol_name"):
                parts = [p for p in str(pid_row["idol_name"]).split() if len(p) >= 1]
                if parts and all(p in hdr_compact for p in parts):
                    has_idol = True
            plan_match = 1 if str(pid_row.get("plan") or "").lower() == default_plan.lower() else 0
            if has_title and has_idol:
                score = (3, plan_match, len(t) + len(nm))
            elif has_idol:
                score = (2, plan_match, len(nm))
            elif has_title:
                score = (1, plan_match, len(t))
            else:
                continue
            if score > best_score:
                best_score = score
                matched_pid = int(pid_row["id"])
                matched_title = str(pid_row.get("title") or "")
                matched_idol = str(pid_row.get("idol_name") or "")
                matched_plan = str(pid_row.get("plan") or matched_plan).lower()
                matched_rec = str(pid_row["recommended_effect"]) if pid_row.get("recommended_effect") else None

        # Parse Vo / Da / Vi stats near y=0.350..0.382 using column crops + upscaled digit OCR
        stats = {"vocal": 180, "dance": 160, "visual": 150}
        vo_v = self._ocr_stat_int(frame[int(h * 0.350) : int(h * 0.382), int(w * 0.29) : int(w * 0.46)])
        da_v = self._ocr_stat_int(frame[int(h * 0.350) : int(h * 0.382), int(w * 0.47) : int(w * 0.65)])
        vi_v = self._ocr_stat_int(frame[int(h * 0.350) : int(h * 0.382), int(w * 0.66) : int(w * 0.86)])
        if vo_v and da_v and vi_v:
            stats = {"vocal": min(3200, vo_v), "dance": min(3200, da_v), "visual": min(3200, vi_v)}
        else:
            band = frame[int(h * 0.350) : int(h * 0.388), int(w * 0.27) : int(w * 0.88)]
            band_up = cv2.resize(band, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            stat_band_txt = _clean_ocr_text(self.reco.en_ocr.recognize_array(band_up).get("text", ""))
            stat_nums = [int(x) for x in re.findall(r"\d{3,4}", stat_band_txt) if 150 <= int(x) <= 3200]
            if len(stat_nums) >= 3:
                stats = {
                    "vocal": min(3200, stat_nums[-3]),
                    "dance": min(3200, stat_nums[-2]),
                    "visual": min(3200, stat_nums[-1]),
                }

        return {
            "p_idol_id": matched_pid,
            "title": matched_title,
            "idol_name": matched_idol,
            "plan": matched_plan,
            "recommended_effect": matched_rec,
            "idol_stats": stats,
        }

    def _parse_detail_frames_stitched(
        self,
        frames: Sequence[np.ndarray],
        *,
        meta: Dict[str, Any],
        active_plan: str,
    ) -> Optional[LoadoutScanResult]:
        """Official primary scanner: stitch frames into one seamless long screenshot, segment every
        rounded card/P-item box, and OCR each complete card once (eliminating cross-frame duplicates,
        clipped edge fragments, and floating button ghosts).

        Returns `None` to fall back to the per-frame parser if stitching fails or no standard
        rounded card frames are detected (e.g. borderless synthetic unit-test frames).
        """
        stitched, h_vp, stitch_clean = self._stitch_detail_viewports(frames)
        if not stitch_clean or stitched is None or h_vp <= 0:
            return None

        boxes = self._segment_stitched_card_boxes(stitched, h_vp)
        if not boxes:
            return None

        W = stitched.shape[1]
        min_gap_header = max(18, int(h_vp * 0.025))
        icon_h_cap = max(120, int(h_vp * 0.174))

        current_section = "p_item"
        # Detect initial section header above Box 0 (handles lists starting directly at スキルカード)
        top_gutter_end = boxes[0][0]
        if top_gutter_end >= min_gap_header:
            top_gutter = stitched[max(0, top_gutter_end - min(top_gutter_end, 110)) : top_gutter_end, 0 : int(W * 0.42)]
            if top_gutter.size > 0:
                tg_up = cv2.resize(top_gutter, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                tg_txt = _clean_ocr_text(self.ocr.recognize_array(tg_up).get("text", ""))
                if "スキルカード" in tg_txt and "Pアイテム" not in tg_txt:
                    current_section = "card"

        parsed_p_items: List[Dict[str, Any]] = []
        seen_p_names: set[str] = set()
        deck_card_ids: List[int] = []
        card_names: List[str] = []
        card_hooks: Dict[int, Dict[str, Any]] = {}
        card_customizations: Dict[int, Dict[str, Any]] = {}
        unique_base_to_idx: Dict[int, int] = {}

        for b_idx, (y1, y2) in enumerate(boxes):
            prev_end = boxes[b_idx - 1][1] if b_idx > 0 else 0
            gap_h = y1 - prev_end
            if b_idx > 0 and gap_h >= min_gap_header:
                gutter = stitched[prev_end:y1, 0 : int(W * 0.42)]
                if gutter.size > 0:
                    g_up = cv2.resize(gutter, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                    g_txt = _clean_ocr_text(self.ocr.recognize_array(g_up).get("text", ""))
                    if "スキルカード" in g_txt:
                        current_section = "card"
                    elif "Pアイテム" in g_txt:
                        # Discard any pre-header profile card accidentally caught above 'Pアイテム'
                        parsed_p_items.clear()
                        seen_p_names.clear()
                        current_section = "p_item"

            crop = stitched[y1:y2, :]
            ch = crop.shape[0]
            text_crop = crop[:, int(W * 0.265) : int(W * 0.94)]
            if text_crop.size == 0:
                continue
            res = self.ocr.recognize_array(text_crop)
            lines = sorted(res.get("lines", []), key=lambda ln: ln["bbox"][1])
            raw_hdr_orig = _normalize_title_line(lines[0]["text"]) if lines else ""
            body_txt = " | ".join(_clean_ocr_text(ln["text"]) for ln in lines)

            if current_section == "p_item":
                raw_hdr = raw_hdr_orig
                if not raw_hdr:
                    t_strip = text_crop[8 : min(ch, 66), :]
                    if t_strip.size > 0:
                        t_up = cv2.resize(t_strip, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                        t_lns = sorted(self.ocr.recognize_array(t_up).get("lines", []), key=lambda ln: ln["bbox"][1])
                        if t_lns:
                            raw_hdr = _normalize_title_line(t_lns[0]["text"])
                if not raw_hdr and not body_txt:
                    continue
                p_info = match_p_item_by_text(raw_hdr, body_txt, p_idol_id=meta.get("p_idol_id"))
                pname_key = p_info["canonical_name"]
                if pname_key not in seen_p_names:
                    seen_p_names.add(pname_key)
                    parsed_p_items.append(p_info)
                continue

            # Skill card box: full intact icon + isolated right-column text
            icon_patch = crop[10 : min(ch - 6, icon_h_cap), int(W * 0.055) : int(W * 0.255)]
            ih, iw = icon_patch.shape[:2] if icon_patch.size > 0 else (0, 0)
            plus_patch = (
                icon_patch[int(ih * 0.25) : int(ih * 0.65), int(iw * 0.72) : iw]
                if ih >= 24 and iw >= 24
                else np.empty((0, 0, 3), dtype=np.uint8)
            )
            has_red_plus = bool(
                plus_patch.size > 0
                and int(
                    (
                        (plus_patch[:, :, 0] > 215)
                        & (plus_patch[:, :, 1] < 135)
                        & (plus_patch[:, :, 2] < 85)
                    ).sum()
                )
                >= 18
            )

            raw_hdr = raw_hdr_orig
            tight_hdr = ""
            need_tight = (not raw_hdr) or ("+" not in raw_hdr and "＋" not in raw_hdr and "十" not in raw_hdr[-2:])
            if need_tight:
                t_strip = text_crop[8 : min(ch, 66), :]
                if t_strip.size > 0:
                    t_up = cv2.resize(t_strip, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                    t_lns = sorted(self.ocr.recognize_array(t_up).get("lines", []), key=lambda ln: ln["bbox"][1])
                    if t_lns:
                        cand_hdr = _normalize_title_line(t_lns[0]["text"])
                        if cand_hdr:
                            tight_hdr = cand_hdr
                            if (not raw_hdr) or ("+" in cand_hdr) or ("＋" in cand_hdr):
                                raw_hdr = cand_hdr

            def _match_title(hdr_s: str) -> Optional[Dict[str, Any]]:
                if not hdr_s:
                    return None
                up_flag = "+" in hdr_s or "＋" in hdr_s or "十" in hdr_s[-2:] or has_red_plus
                return (
                    self.reco.match_card_by_name(hdr_s, plan=active_plan, upgraded=up_flag)
                    or self.reco.match_card_by_name(hdr_s, plan="sense", upgraded=up_flag)
                    or self.reco.match_card_by_name(hdr_s, plan="logic", upgraded=up_flag)
                )

            matched_card = _match_title(raw_hdr)
            alt_hdr = raw_hdr_orig if raw_hdr == tight_hdr else tight_hdr
            if matched_card is None and alt_hdr and alt_hdr != raw_hdr:
                matched_card = _match_title(alt_hdr)
            if matched_card is None and not need_tight:
                t_strip = text_crop[8 : min(ch, 66), :]
                if t_strip.size > 0:
                    t_up = cv2.resize(t_strip, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                    t_lns = sorted(self.ocr.recognize_array(t_up).get("lines", []), key=lambda ln: ln["bbox"][1])
                    if t_lns:
                        matched_card = _match_title(_normalize_title_line(t_lns[0]["text"]))
            if matched_card is None and body_txt:
                if "ターン追加" in body_txt and ("好印象" in body_txt or "スキルカード使用数追加" in body_txt):
                    is_up_body = has_red_plus or "+" in raw_hdr or "＋" in raw_hdr
                    if "やる気" in body_txt and "好印象" not in body_txt:
                        star_cid = 955 if (is_up_body or "スキルカードを引く" in body_txt) else 954
                    else:
                        star_cid = (
                            171
                            if (is_up_body or "スキルカードを引く" in body_txt or "好印象消費1" in body_txt)
                            else 170
                        )
                    matched_card = self.db.get_card_by_id(star_cid)
            if matched_card is None:
                continue

            cid = int(matched_card["id"])
            card_row = matched_card
            if (
                card_row.get("is_unique_in_deck") is None
                or card_row.get("is_unique") is None
                or card_row.get("available_customization_ids_json") is None
            ):
                card_row = self.db.get_card_by_id(cid) or card_row
            base_id = int(card_row.get("base_id") or cid)
            is_upgraded = bool(card_row.get("upgraded"))
            is_unique_scan = bool(
                card_row.get("is_unique_in_deck")
                or card_row.get("is_unique")
                or ("重複不可" in str(card_row.get("description") or ""))
            )

            hooks: Dict[str, Any] = {}
            dsl_a = str(card_row.get("dsl_actions") or "")
            if "レッスン開始時手札に入る" in body_txt:
                hooks["force_initial_hand"] = True
            if (
                "removeRandom[trouble" not in dsl_a
                and (
                    "トラブルカードを除外" in body_txt
                    or "トラブルカード1枚を除外" in body_txt
                    or "トラブルカードを1枚除外" in body_txt
                    or "眠気を除外" in body_txt
                    or (
                        "トラブル" in body_txt
                        and "除外" in body_txt
                        and cid not in (426, 427)
                        and "除外以外" not in body_txt
                        and "除外にある" not in body_txt
                    )
                )
            ):
                hooks["exiles_trouble_on_play"] = True
            if "スキルカード使用数追加" in body_txt or "使用数追加" in body_txt:
                if "cardUsesRemaining+=" not in dsl_a:
                    hooks["free_extra_use_first_play"] = True
            if "カスタマイズ" in body_txt:
                hooks["has_customization_marker"] = True

            badge_detected, badge_count = self._detect_icon_customization_badge(icon_patch)
            if badge_detected:
                hooks["has_customization_marker"] = True
            raw_avail_cust = card_row.get("available_customization_ids_json")
            try:
                avail_cust_ids = [int(x) for x in json.loads(raw_avail_cust or "[]") if int(x) > 0]
            except Exception:
                avail_cust_ids = []
            obs_cost: Optional[int] = None
            if 29 in avail_cust_ids and (badge_detected or hooks.get("has_customization_marker")):
                obs_cost = self._ocr_icon_cost_badge(icon_patch)
            inferred_cust = infer_card_customizations_from_scan(
                self.db,
                card_row,
                body_txt,
                badge_detected=badge_detected,
                badge_count=badge_count,
                observed_cost=obs_cost,
                has_customization_marker=bool(hooks.get("has_customization_marker")),
            )

            # Final safety guardrail: 重複不可 cards are globally unique by base_id
            target_cid = cid
            if is_unique_scan and base_id in unique_base_to_idx:
                dup_idx = unique_base_to_idx[base_id]
                old_cid = deck_card_ids[dup_idx]
                old_row = self.db.get_card_by_id(old_cid)
                if is_upgraded and not bool((old_row or {}).get("upgraded")):
                    deck_card_ids[dup_idx] = cid
                    card_names[dup_idx] = str(card_row["name"])
                    if old_cid in card_hooks:
                        migrated_h = dict(card_hooks.pop(old_cid))
                        migrated_h.update(card_hooks.get(cid, {}))
                        card_hooks[cid] = migrated_h
                    if old_cid in card_customizations and cid not in card_customizations:
                        card_customizations[cid] = card_customizations.pop(old_cid)
                    target_cid = cid
                else:
                    target_cid = old_cid
            else:
                new_idx = len(deck_card_ids)
                deck_card_ids.append(cid)
                card_names.append(str(card_row["name"]))
                if is_unique_scan:
                    unique_base_to_idx[base_id] = new_idx

            if hooks:
                merged_h = dict(card_hooks.get(target_cid, {}))
                merged_h.update(hooks)
                card_hooks[target_cid] = merged_h
            if inferred_cust:
                prev_cust = card_customizations.get(target_cid)
                prev_sum = sum(int(v or 0) for v in ((prev_cust or {}).get("levels") or {}).values())
                new_sum = sum(int(v or 0) for v in (inferred_cust.get("levels") or {}).values())
                if prev_cust is None or new_sum >= prev_sum:
                    card_customizations[target_cid] = inferred_cust

        if not deck_card_ids and not parsed_p_items:
            return None

        parsed_p_items = self._postprocess_p_items(parsed_p_items, meta.get("p_idol_id"))
        return LoadoutScanResult(
            p_idol_id=meta["p_idol_id"],
            idol_name=meta["idol_name"],
            title=meta["title"],
            plan=active_plan,
            recommended_effect=meta["recommended_effect"],
            idol_stats=meta["idol_stats"],
            deck_card_ids=deck_card_ids,
            card_names=card_names,
            p_items=parsed_p_items,
            card_memory_hooks=card_hooks,
            card_customizations=card_customizations,
            screenshots_scanned=len(frames),
        )

    def parse_detail_frames(
        self,
        frames: Sequence[np.ndarray],
        *,
        plan: str = "logic",
    ) -> LoadoutScanResult:
        """Parse captured list-view frames of the 基本情報 detail modal into LoadoutScanResult.

        Primary official mode: stitches all scrolled viewports into a single ghost-free long screenshot,
        segments every rounded card/P-item box, and OCRs each complete entry once. Automatically falls
        back to per-frame overlap alignment when frames lack standard card borders or suffer un-overlapped drops.
        """
        if not frames:
            return LoadoutScanResult(plan=plan.lower())

        if hasattr(self.reco, "set_p_idol_id"):
            self.reco.set_p_idol_id(None)
        meta = self._parse_header_metadata(frames[0], default_plan=plan)
        active_plan = meta["plan"]
        if meta.get("p_idol_id") is not None and hasattr(self.reco, "set_p_idol_id"):
            self.reco.set_p_idol_id(meta["p_idol_id"])

        stitched_res = self._parse_detail_frames_stitched(
            frames,
            meta=meta,
            active_plan=active_plan,
        )
        if stitched_res is not None:
            return stitched_res

        cum_scroll = 0
        prev_vp: Optional[np.ndarray] = None
        current_section = "p_item"
        seen_entries: List[Tuple[int, str]] = []
        parsed_p_items: List[Dict[str, Any]] = []
        seen_p_names: set[str] = set()
        deck_card_ids: List[int] = []
        card_names: List[str] = []
        card_hooks: Dict[int, Dict[str, Any]] = {}
        card_customizations: Dict[int, Dict[str, Any]] = {}
        # Card-level tracking for overlap alignment, base_id dedup, and same-frame consecutive duplicate gating
        recorded_cards: List[Dict[str, Any]] = []
        prev_frame_mapped: List[Tuple[int, int, int]] = []  # (deck_idx, base_id, sy1)

        def _merge_card_meta_at(deck_idx: int, card_obs: Dict[str, Any]) -> None:
            old_cid = deck_card_ids[deck_idx]
            new_cid = int(card_obs["cid"])
            old_row = self.db.get_card_by_id(old_cid)
            old_up = bool((old_row or {}).get("upgraded"))
            target_cid = old_cid
            if card_obs["is_upgraded"] and not old_up:
                deck_card_ids[deck_idx] = new_cid
                card_names[deck_idx] = str(card_obs["name"])
                recorded_cards[deck_idx]["cid"] = new_cid
                if old_cid in card_hooks:
                    migrated_h = dict(card_hooks.pop(old_cid))
                    migrated_h.update(card_hooks.get(new_cid, {}))
                    card_hooks[new_cid] = migrated_h
                if old_cid in card_customizations and new_cid not in card_customizations:
                    card_customizations[new_cid] = card_customizations.pop(old_cid)
                target_cid = new_cid
            if card_obs["hooks"]:
                merged_h = dict(card_hooks.get(target_cid, {}))
                merged_h.update(card_obs["hooks"])
                card_hooks[target_cid] = merged_h
            if card_obs["cust"]:
                prev_cust = card_customizations.get(target_cid)
                prev_sum = sum(int(v or 0) for v in ((prev_cust or {}).get("levels") or {}).values())
                new_sum = sum(int(v or 0) for v in (card_obs["cust"].get("levels") or {}).values())
                if prev_cust is None or new_sum >= prev_sum:
                    card_customizations[target_cid] = card_obs["cust"]

        for f_idx, frame in enumerate(frames):
            h, w = frame.shape[:2]
            y_top, y_bot = int(h * 0.254), int(h * 0.858)
            vp = frame[y_top:y_bot, :]
            frame_dy = 0
            frame_corr = 0.0
            scroll_added = 0
            if prev_vp is not None:
                dy, corr = self._estimate_scroll_delta(prev_vp, vp)
                frame_dy = int(dy)
                frame_corr = float(corr)
                if corr >= 0.72:
                    if dy > 0:
                        scroll_added = int(dy)
                elif dy > 0 and corr >= 0.50:
                    scroll_added = int(dy)
                else:
                    # Only fall back to +520 when viewport genuinely changed (never duplicate bottom-of-list bounce frames)
                    diff_vp = float(np.mean(np.abs(vp.astype(np.float32) - prev_vp.astype(np.float32))))
                    if diff_vp > 12.0:
                        scroll_added = 520
                cum_scroll += scroll_added
            prev_vp = vp

            res = self.ocr.recognize_array(vp)
            lines = sorted(res.get("lines", []), key=lambda ln: ln["bbox"][1])

            # Track visible section headers ('Pアイテム', 'スキルカード') strictly in left gutter (x < 0.16*w)
            sec_markers: List[Tuple[int, str]] = []
            for ln in lines:
                t = _clean_ocr_text(ln["text"])
                if ln["bbox"][0] < int(w * 0.16) and len(t) <= 12:
                    if t.startswith("Pアイテム"):
                        sec_markers.append((ln["bbox"][1], "p_item"))
                    elif t.startswith("スキルカード"):
                        sec_markers.append((ln["bbox"][1], "card"))
            sec_markers.sort(key=lambda pair: pair[0])

            first_sec_y = sec_markers[0][0] if sec_markers else None
            spans = self._find_left_icon_spans(vp, w)
            frame_cards: List[Dict[str, Any]] = []
            for sp_idx, (sy1, sy2) in enumerate(spans):
                # On page 0, ignore avatar/star icons above the first 'Pアイテム' section header
                if f_idx == 0 and first_sec_y is not None and sy1 < first_sec_y:
                    continue
                # Skip top-clipped icons whose title/top effects scrolled above viewport (already scanned on f_idx-1),
                # and bottom slivers
                if (f_idx > 0 and sy1 <= 6 and (sy2 - sy1) < 125) or sy1 < 0 or sy1 > vp.shape[0] - 32:
                    continue
                doc_y = cum_scroll + sy1

                if current_section == "p_item" and sy1 >= 45 and not any(m == "card" and my < sy1 for my, m in sec_markers):
                    hdr_strip = vp[max(0, sy1 - 90) : sy1, 0 : int(w * 0.26)]
                    if hdr_strip.size > 0:
                        strip_up = cv2.resize(hdr_strip, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                        for sln in self.ocr.recognize_array(strip_up).get("lines", []):
                            st = _clean_ocr_text(sln["text"])
                            if st.startswith("スキルカード") and len(st) <= 12:
                                sec_markers.append((max(0, sy1 - 20), "card"))
                                sec_markers.sort(key=lambda pair: pair[0])
                                break

                item_sec = current_section
                for my, m_sec in sec_markers:
                    if my < sy1:
                        item_sec = m_sec

                if item_sec == "p_item" and any(abs(doc_y - old_y) < 30 for old_y, _old_k in seen_entries):
                    current_section = item_sec
                    continue

                hdr_lines = [
                    ln for ln in lines
                    if sy1 - 24 <= ln["bbox"][1] <= sy1 + 48 and ln["bbox"][0] >= int(w * 0.16)
                ]
                box_lines = [
                    ln for ln in lines
                    if sy1 - 24 <= ln["bbox"][1] <= sy2 + 135 and ln["bbox"][0] >= int(w * 0.16)
                ]
                raw_hdr_orig = _normalize_title_line(hdr_lines[0]["text"]) if hdr_lines else ""
                raw_hdr = raw_hdr_orig
                body_txt = " | ".join(_clean_ocr_text(ln["text"]) for ln in box_lines)

                # Always run 2x upscaled tight title-band fallback when header is missing or lacks '+' on cards
                # (keep raw_hdr_orig as fallback so noisy tight-crop text never clobbers a valid full-vp match!)
                need_tight_title = (not raw_hdr) or (
                    item_sec != "p_item" and ("+" not in raw_hdr and "＋" not in raw_hdr and "十" not in raw_hdr[-2:])
                )
                tight_hdr = ""
                if need_tight_title:
                    t_crop = vp[max(0, sy1 - 12) : min(vp.shape[0], sy1 + 46), int(w * 0.265) : int(w * 0.90)]
                    if t_crop.size > 0:
                        t_up = cv2.resize(t_crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                        t_lines = sorted(self.ocr.recognize_array(t_up).get("lines", []), key=lambda ln: ln["bbox"][1])
                        if t_lines:
                            cand_hdr = _normalize_title_line(t_lines[0]["text"])
                            if cand_hdr:
                                tight_hdr = cand_hdr
                                if (not raw_hdr) or ("+" in cand_hdr) or ("＋" in cand_hdr):
                                    raw_hdr = cand_hdr

                if not raw_hdr and not body_txt:
                    continue

                if item_sec == "p_item":
                    p_info = match_p_item_by_text(raw_hdr, body_txt, p_idol_id=meta.get("p_idol_id"))
                    pname_key = p_info["canonical_name"]
                    entry_key = f"p:{pname_key}"
                    if any(
                        (old_k == entry_key and abs(doc_y - old_y) < 115)
                        or (old_k != entry_key and abs(doc_y - old_y) < 42)
                        for old_y, old_k in seen_entries
                    ):
                        current_section = item_sec
                        continue
                    seen_entries.append((doc_y, entry_key))
                    if pname_key not in seen_p_names:
                        seen_p_names.add(pname_key)
                        parsed_p_items.append(p_info)
                else:
                    plus_patch = vp[
                        max(0, sy1 + 38) : min(vp.shape[0], sy1 + 88),
                        int(w * 0.218) : int(w * 0.250),
                    ]
                    has_red_plus = bool(
                        plus_patch.size > 0
                        and int(
                            (
                                (plus_patch[:, :, 0] > 215)
                                & (plus_patch[:, :, 1] < 135)
                                & (plus_patch[:, :, 2] < 85)
                            ).sum()
                        )
                        >= 20
                    )
                    is_up = "+" in raw_hdr or "＋" in raw_hdr or "十" in raw_hdr[-2:] or has_red_plus
                    matched_card = (
                        self.reco.match_card_by_name(raw_hdr, plan=active_plan, upgraded=is_up)
                        if raw_hdr
                        else None
                    )
                    if matched_card is None and raw_hdr:
                        matched_card = self.reco.match_card_by_name(raw_hdr, plan="sense", upgraded=is_up)
                    if matched_card is None and raw_hdr:
                        matched_card = self.reco.match_card_by_name(raw_hdr, plan="logic", upgraded=is_up)
                    # Try alternative header (tight_hdr or raw_hdr_orig) if primary failed to match
                    alt_hdr = raw_hdr_orig if raw_hdr == tight_hdr else tight_hdr
                    if matched_card is None and alt_hdr and alt_hdr != raw_hdr:
                        alt_up = "+" in alt_hdr or "＋" in alt_hdr or "十" in alt_hdr[-2:] or has_red_plus
                        matched_card = (
                            self.reco.match_card_by_name(alt_hdr, plan=active_plan, upgraded=alt_up)
                            or self.reco.match_card_by_name(alt_hdr, plan="sense", upgraded=alt_up)
                            or self.reco.match_card_by_name(alt_hdr, plan="logic", upgraded=alt_up)
                        )
                    # Retry tight-title crop if full-viewport OCR misread the card name completely
                    if matched_card is None and not need_tight_title:
                        t_crop = vp[max(0, sy1 - 12) : min(vp.shape[0], sy1 + 46), int(w * 0.265) : int(w * 0.90)]
                        if t_crop.size > 0:
                            t_up = cv2.resize(t_crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                            t_lines = sorted(self.ocr.recognize_array(t_up).get("lines", []), key=lambda ln: ln["bbox"][1])
                            if t_lines:
                                retry_hdr = _normalize_title_line(t_lines[0]["text"])
                                if retry_hdr:
                                    retry_up = "+" in retry_hdr or "＋" in retry_hdr or "十" in retry_hdr[-2:] or has_red_plus
                                    matched_card = (
                                        self.reco.match_card_by_name(retry_hdr, plan=active_plan, upgraded=retry_up)
                                        or self.reco.match_card_by_name(retry_hdr, plan="sense", upgraded=retry_up)
                                        or self.reco.match_card_by_name(retry_hdr, plan="logic", upgraded=retry_up)
                                    )
                    if matched_card is None and body_txt and (f_idx == 0 or sy1 > 10):
                        if "ターン追加" in body_txt and ("好印象" in body_txt or "スキルカード使用数追加" in body_txt):
                            if "やる気" in body_txt and "好印象" not in body_txt:
                                star_cid = 955 if (is_up or "スキルカードを引く" in body_txt) else 954
                            else:
                                star_cid = (
                                    171
                                    if (is_up or "スキルカードを引く" in body_txt or "好印象消費1" in body_txt)
                                    else 170
                                )
                            matched_card = self.db.get_card_by_id(star_cid)
                    if matched_card is not None:
                        cid = int(matched_card["id"])
                        card_row = matched_card
                        if (
                            card_row.get("is_unique_in_deck") is None
                            or card_row.get("is_unique") is None
                            or card_row.get("available_customization_ids_json") is None
                        ):
                            card_row = self.db.get_card_by_id(cid) or card_row
                        base_id = int(card_row.get("base_id") or cid)
                        is_upgraded = bool(card_row.get("upgraded"))
                        is_unique_scan = bool(
                            card_row.get("is_unique_in_deck")
                            or card_row.get("is_unique")
                            or ("重複不可" in str(card_row.get("description") or ""))
                        )

                        hooks: Dict[str, Any] = {}
                        dsl_a = str(card_row.get("dsl_actions") or "")
                        if "レッスン開始時手札に入る" in body_txt:
                            hooks["force_initial_hand"] = True
                        if (
                            "removeRandom[trouble" not in dsl_a
                            and (
                                "トラブルカードを除外" in body_txt
                                or "トラブルカード1枚を除外" in body_txt
                                or "トラブルカードを1枚除外" in body_txt
                                or "眠気を除外" in body_txt
                                or (
                                    "トラブル" in body_txt
                                    and "除外" in body_txt
                                    and cid not in (426, 427)
                                    and "除外以外" not in body_txt
                                    and "除外にある" not in body_txt
                                )
                            )
                        ):
                            hooks["exiles_trouble_on_play"] = True
                        if "スキルカード使用数追加" in body_txt or "使用数追加" in body_txt:
                            if "cardUsesRemaining+=" not in dsl_a:
                                hooks["free_extra_use_first_play"] = True
                        if "カスタマイズ" in body_txt:
                            hooks["has_customization_marker"] = True

                        icon_patch = vp[max(0, sy1 - 4) : min(vp.shape[0], sy2 + 4), int(w * 0.060) : int(w * 0.252)]
                        badge_detected, badge_count = self._detect_icon_customization_badge(icon_patch)
                        if badge_detected:
                            hooks["has_customization_marker"] = True
                        next_sy1 = spans[sp_idx + 1][0] if sp_idx + 1 < len(spans) else (sy2 + 135)
                        effect_bot = min(sy2 + 135, next_sy1 - 8)
                        card_eff_lines = [
                            ln for ln in lines
                            if sy1 - 24 <= ln["bbox"][1] <= effect_bot and ln["bbox"][0] >= int(w * 0.16)
                        ]
                        card_eff_txt = " | ".join(_clean_ocr_text(ln["text"]) for ln in card_eff_lines) or body_txt

                        raw_avail_cust = card_row.get("available_customization_ids_json")
                        try:
                            avail_cust_ids = [int(x) for x in json.loads(raw_avail_cust or "[]") if int(x) > 0]
                        except Exception:
                            avail_cust_ids = []
                        obs_cost: Optional[int] = None
                        if 29 in avail_cust_ids and (badge_detected or hooks.get("has_customization_marker")):
                            obs_cost = self._ocr_icon_cost_badge(icon_patch)
                        inferred_cust = infer_card_customizations_from_scan(
                            self.db,
                            card_row,
                            card_eff_txt,
                            badge_detected=badge_detected,
                            badge_count=badge_count,
                            observed_cost=obs_cost,
                            has_customization_marker=bool(hooks.get("has_customization_marker")),
                        )

                        card_obs = {
                            "sy1": int(sy1),
                            "sy2": int(sy2),
                            "doc_y": int(doc_y),
                            "cid": cid,
                            "base_id": base_id,
                            "name": str(matched_card["name"]),
                            "is_upgraded": is_upgraded,
                            "is_unique": is_unique_scan,
                            "hooks": hooks,
                            "cust": inferred_cust,
                        }
                        # Within the same single frame, merge accidental split spans (<75px apart) of the same card
                        if (
                            frame_cards
                            and frame_cards[-1]["base_id"] == base_id
                            and (sy1 - frame_cards[-1]["sy1"]) < 75
                        ):
                            prev_fc = frame_cards[-1]
                            if is_upgraded and not prev_fc["is_upgraded"]:
                                prev_fc["cid"] = cid
                                prev_fc["name"] = card_obs["name"]
                                prev_fc["is_upgraded"] = True
                            prev_fc["hooks"].update(hooks)
                            if inferred_cust:
                                prev_fc["cust"] = inferred_cust
                        else:
                            frame_cards.append(card_obs)

                current_section = item_sec

            # Reconcile this frame's cards against recorded_cards:
            # 1) Suffix-prefix overlap alignment against prev_frame_mapped (resilient to scroll dy drift / +520 fallback)
            # 2) Global base_id uniqueness for 重複不可 cards (max 1 copy, upgrading/merging metadata in place)
            # 3) Unified base_id doc_y proximity deduplication (base & '+' share the 115px window)
            # 4) Strict cross-frame consecutive duplicate guard: a non-unique card may only be appended
            #    consecutively after the same base_id if THIS single frame captured >= (tail_run + 1) distinct copies!
            cur_frame_mapped: List[Tuple[int, int, int]] = []
            if frame_cards:
                # Verify template-matched frame_dy against observed card identities:
                # list rows share nearly identical white/gray card layouts, so cv2.matchTemplate
                # can occasionally alias card i to card i+1 with high corr (>0.9) and wrong dy.
                dy_trusted = bool(frame_corr >= 0.72 and frame_dy >= -8)
                if dy_trusted and prev_frame_mapped:
                    dy_agree = 0
                    dy_conflict = 0
                    for _p_didx, p_base, p_sy1 in prev_frame_mapped:
                        for fc_chk in frame_cards:
                            if abs((p_sy1 - fc_chk["sy1"]) - frame_dy) <= 55:
                                if p_base == fc_chk["base_id"]:
                                    dy_agree += 1
                                else:
                                    dy_conflict += 1
                    if dy_conflict > 0 and dy_agree == 0:
                        dy_trusted = False

                overlap_k = 0
                overlap_deltas: List[int] = []
                if prev_frame_mapped:
                    max_k = min(len(prev_frame_mapped), len(frame_cards))
                    for k_cand in range(max_k, 0, -1):
                        p_slice = prev_frame_mapped[-k_cand:]
                        c_slice = frame_cards[:k_cand]
                        if not all(p_slice[j][1] == c_slice[j]["base_id"] for j in range(k_cand)):
                            continue
                        deltas = [p_slice[j][2] - c_slice[j]["sy1"] for j in range(k_cand)]
                        if any(d < -35 or d > 780 for d in deltas):
                            continue
                        if k_cand >= 2 and (max(deltas) - min(deltas)) > 85:
                            continue
                        if dy_trusted:
                            if any(abs(d - frame_dy) > 95 for d in deltas):
                                continue
                        overlap_k = k_cand
                        overlap_deltas = deltas
                        break

                # When template matching was noisy or row-aliased (not dy_trusted) and overlap_k matched real cards,
                # correct cum_scroll so a bad dy / +520 fallback never drifts doc_y for the rest of the scan.
                if overlap_k > 0 and (not dy_trusted) and overlap_deltas:
                    sorted_d = sorted(overlap_deltas)
                    est_dy = max(0, int(sorted_d[len(sorted_d) // 2]))
                    if est_dy != scroll_added:
                        delta_fix = est_dy - scroll_added
                        cum_scroll += delta_fix
                        for fc_fix in frame_cards:
                            fc_fix["doc_y"] += delta_fix

                if overlap_k > 0:
                    for j in range(overlap_k):
                        prev_didx = prev_frame_mapped[-overlap_k + j][0]
                        fc = frame_cards[j]
                        _merge_card_meta_at(prev_didx, fc)
                        recorded_cards[prev_didx]["doc_y"] = fc["doc_y"]
                        recorded_cards[prev_didx]["last_frame"] = f_idx
                        recorded_cards[prev_didx]["last_sy1"] = fc["sy1"]
                        cur_frame_mapped.append((prev_didx, fc["base_id"], fc["sy1"]))
                elif (not dy_trusted) and prev_frame_mapped:
                    # Fallback when template matching failed/aliased AND a clipped bottom card was dropped by OCR:
                    # if frame_cards[0] matches one of the last 2 cards of prev_frame with a sane upward shift,
                    # link it to that existing entry instead of duplicating it.
                    fc0 = frame_cards[0]
                    for p_didx, p_base, p_sy1 in reversed(prev_frame_mapped[-2:]):
                        shift0 = p_sy1 - fc0["sy1"]
                        if p_base == fc0["base_id"] and -35 <= shift0 <= 650:
                            est_dy = max(0, int(shift0))
                            if est_dy != scroll_added:
                                delta_fix = est_dy - scroll_added
                                cum_scroll += delta_fix
                                for fc_fix in frame_cards:
                                    fc_fix["doc_y"] += delta_fix
                            _merge_card_meta_at(p_didx, fc0)
                            recorded_cards[p_didx]["doc_y"] = fc0["doc_y"]
                            recorded_cards[p_didx]["last_frame"] = f_idx
                            recorded_cards[p_didx]["last_sy1"] = fc0["sy1"]
                            cur_frame_mapped.append((p_didx, fc0["base_id"], fc0["sy1"]))
                            overlap_k = 1
                            break

                for j in range(overlap_k, len(frame_cards)):
                    fc = frame_cards[j]
                    cid = fc["cid"]
                    base_id = fc["base_id"]
                    doc_y = fc["doc_y"]
                    entry_key = f"cb:{base_id}"

                    # Layer 1: 重複不可 (`is_unique`) cards are strictly unique globally by base_id
                    if fc["is_unique"]:
                        dup_idx = next(
                            (rc["deck_idx"] for rc in recorded_cards if rc["base_id"] == base_id),
                            None,
                        )
                        if dup_idx is not None:
                            _merge_card_meta_at(dup_idx, fc)
                            if abs(doc_y - recorded_cards[dup_idx]["doc_y"]) < 115:
                                recorded_cards[dup_idx]["doc_y"] = doc_y
                                recorded_cards[dup_idx]["last_frame"] = f_idx
                                recorded_cards[dup_idx]["last_sy1"] = fc["sy1"]
                            seen_entries.append((doc_y, entry_key))
                            cur_frame_mapped.append((dup_idx, base_id, fc["sy1"]))
                            continue

                    # Layer 2: Unified base_id coordinate proximity check (covers base <-> '+' misreads)
                    prox_idx: Optional[int] = None
                    for rc in reversed(recorded_cards):
                        dy_rec = abs(doc_y - rc["doc_y"])
                        if rc["base_id"] == base_id and dy_rec < 115:
                            # Do NOT collapse two genuinely distinct cards within the SAME single frame
                            if rc["last_frame"] == f_idx and abs(fc["sy1"] - rc["last_sy1"]) >= 75:
                                continue
                            prox_idx = rc["deck_idx"]
                            break
                        if dy_trusted and rc["base_id"] != base_id and dy_rec < 42:
                            if rc["last_frame"] == f_idx and abs(fc["sy1"] - rc["last_sy1"]) >= 75:
                                continue
                            prox_idx = rc["deck_idx"]
                            break
                    if prox_idx is not None:
                        if recorded_cards[prox_idx]["base_id"] == base_id:
                            _merge_card_meta_at(prox_idx, fc)
                            recorded_cards[prox_idx]["doc_y"] = doc_y
                            recorded_cards[prox_idx]["last_frame"] = f_idx
                            recorded_cards[prox_idx]["last_sy1"] = fc["sy1"]
                            cur_frame_mapped.append((prox_idx, base_id, fc["sy1"]))
                        seen_entries.append((doc_y, entry_key))
                        continue

                    # Layer 3: Strict cross-frame consecutive duplicate guard for non-unique cards:
                    # Only allow appending a consecutive copy of `base_id` if THIS single frame captured
                    # at least (tail_run_len + 1) distinct consecutive copies of `base_id` in one screenshot!
                    tail_run_len = 0
                    for rc in reversed(recorded_cards):
                        if rc["base_id"] == base_id:
                            tail_run_len += 1
                        else:
                            break
                    if tail_run_len > 0:
                        in_frame_consec_run = 1
                        k_back = j - 1
                        while k_back >= 0 and frame_cards[k_back]["base_id"] == base_id:
                            in_frame_consec_run += 1
                            k_back -= 1
                        if tail_run_len + 1 > in_frame_consec_run:
                            last_idx = recorded_cards[-1]["deck_idx"]
                            _merge_card_meta_at(last_idx, fc)
                            recorded_cards[last_idx]["doc_y"] = doc_y
                            recorded_cards[last_idx]["last_frame"] = f_idx
                            recorded_cards[last_idx]["last_sy1"] = fc["sy1"]
                            seen_entries.append((doc_y, entry_key))
                            cur_frame_mapped.append((last_idx, base_id, fc["sy1"]))
                            continue

                    # Commit genuinely new card entry
                    new_idx = len(deck_card_ids)
                    deck_card_ids.append(cid)
                    card_names.append(fc["name"])
                    recorded_cards.append(
                        {
                            "deck_idx": new_idx,
                            "cid": cid,
                            "base_id": base_id,
                            "doc_y": doc_y,
                            "last_frame": f_idx,
                            "last_sy1": fc["sy1"],
                            "is_unique": fc["is_unique"],
                        }
                    )
                    _merge_card_meta_at(new_idx, fc)
                    seen_entries.append((doc_y, entry_key))
                    cur_frame_mapped.append((new_idx, base_id, fc["sy1"]))

            if cur_frame_mapped:
                prev_frame_mapped = cur_frame_mapped

            if sec_markers:
                current_section = sec_markers[-1][1]

        parsed_p_items = self._postprocess_p_items(parsed_p_items, meta.get("p_idol_id"))

        return LoadoutScanResult(
            p_idol_id=meta["p_idol_id"],
            idol_name=meta["idol_name"],
            title=meta["title"],
            plan=active_plan,
            recommended_effect=meta["recommended_effect"],
            idol_stats=meta["idol_stats"],
            deck_card_ids=deck_card_ids,
            card_names=card_names,
            p_items=parsed_p_items,
            card_memory_hooks=card_hooks,
            card_customizations=card_customizations,
            screenshots_scanned=len(frames),
        )

    def scan_via_controller(
        self,
        controller: BaseController,
        *,
        open_xy: Tuple[int, int] = (240, 1185),
        open_via_long_press: bool = True,
        plan: str = "logic",
        max_scrolls: int = 48,
    ) -> LoadoutScanResult:
        """Open detail modal via long-press or button click, scan full list, and close modal cleanly."""
        list_markers = ("終了時", "増加時", "獲得時", "使用時", "直接効果", "好印象", "やる気", "好調", "集中", "全力")
        setup_screen_markers = (
            "アイドル選択",
            "開始確認",
            "プロデュース開始",
            "育成情報",
            "特訓段階",
            "獲得量上昇",
            "Pアイドル設定",
        )
        strict_modal_markers = (
            "基本情報",
            "アビリティ",
            "履歴",
            "所持Pアイテム",
            "所持スキルカード",
            "Pアイテム",
        )

        frame0: Optional[np.ndarray] = None
        top_txt = ""
        modal_opened = False
        for attempt in range(2):
            dur_ms = 950 if attempt == 0 else 1050
            if open_via_long_press:
                controller.long_press(open_xy[0], open_xy[1], duration_ms=dur_ms)
            else:
                controller.click(open_xy[0], open_xy[1])
            time.sleep(1.3 if attempt == 0 else 1.5)

            frame0 = controller.screencap()
            h, w = frame0.shape[:2]
            hdr_txt = _clean_ocr_text(self.ocr.recognize_array(frame0[int(h * 0.14) : int(h * 0.42), :]).get("text", ""))
            body_full_txt = _clean_ocr_text(
                self.ocr.recognize_array(frame0[int(h * 0.40) : int(h * 0.90), :]).get("text", "")
            )
            top_txt = _clean_ocr_text(self.ocr.recognize_array(frame0[int(h * 0.42) : int(h * 0.88), int(w * 0.24) :]).get("text", ""))
            nav_bar_txt = _clean_ocr_text(self.ocr.recognize_array(frame0[int(h * 0.83) : int(h * 0.92), :]).get("text", ""))
            combined = hdr_txt + " " + body_full_txt + " " + top_txt + " " + nav_bar_txt
            is_still_setup = any(sm in combined for sm in setup_screen_markers)
            has_modal_marker = any(tok in combined for tok in strict_modal_markers) or any(tok in combined for tok in list_markers)
            if (not is_still_setup) and has_modal_marker:
                modal_opened = True
                break
            if attempt == 0:
                time.sleep(0.8)

        if not modal_opened or frame0 is None:
            # Modal did not open — do NOT click '<<' back so setup stays on 1.アイドル選択 for safe retry
            return LoadoutScanResult(plan=plan.lower(), screenshots_scanned=0)

        h, w = frame0.shape[:2]

        # If currently in icon-grid view, click the list toggle pill and verify list markers appear
        use_humanize = bool(
            getattr(controller, "is_live_controller", False)
            and getattr(getattr(controller, "config", None), "humanize", True)
        )
        from demo.maa_bridge.click_zones import CALIBRATED_ZONES, sample_point_in_bbox
        from demo.schemas import BoundingBox

        if not any(tok in top_txt for tok in list_markers):
            for _tog_try in range(3):
                if use_humanize:
                    tog_box = CALIBRATED_ZONES["modal_list_toggle"].to_bbox(w, h)
                    tx, ty = sample_point_in_bbox(tog_box, shape="pill", apply_inset=True, frame_size=(w, h))
                else:
                    tx = int(round(w * (648.0 / 720.0)))
                    ty = int(round(h * (1312.0 / 1600.0)))
                controller.click(tx, ty)
                time.sleep(1.0)
                frame0 = controller.screencap()
                h, w = frame0.shape[:2]
                top_txt = _clean_ocr_text(
                    self.ocr.recognize_array(frame0[int(h * 0.42) : int(h * 0.88), int(w * 0.24) :]).get("text", "")
                )
                if any(tok in top_txt for tok in list_markers):
                    break
            if not any(tok in top_txt for tok in list_markers):
                self._dismiss_detail_modal(controller, frame0)
                return LoadoutScanResult(plan=plan.lower(), screenshots_scanned=0)

        frames: List[np.ndarray] = []
        prev_vp: Optional[np.ndarray] = None
        stale_count = 0
        for s_idx in range(max_scrolls):
            cur = controller.screencap()
            frames.append(cur)
            y_top, y_bot = int(h * 0.254), int(h * 0.858)
            cur_vp = cur[y_top:y_bot, :]
            if prev_vp is not None:
                dy, corr, mae = self._estimate_stitch_scroll_delta(prev_vp, cur_vp)
                if mae >= 500.0:
                    dy, corr = self._estimate_scroll_delta(prev_vp, cur_vp)
                if corr >= 0.94 and abs(dy) <= 8:
                    stale_count += 1
                    if stale_count >= 3:
                        break
                else:
                    stale_count = 0
            prev_vp = cur_vp
            if s_idx + 1 < max_scrolls:
                if use_humanize:
                    sx1 = int(round(w * random.uniform(0.36, 0.64)))
                    sx2 = max(int(w * 0.28), min(int(w * 0.72), sx1 + random.randint(-18, 18)))
                    sy1 = int(round(h * random.uniform(0.675, 0.725)))
                    sy2 = int(round(sy1 - h * random.uniform(0.190, 0.215)))
                    dur_sw = random.randint(880, 1020)
                    controller.swipe(sx1, sy1, sx2, sy2, duration_ms=dur_sw)
                else:
                    sx = int(round(w * 0.50))
                    sy1 = int(round(h * 0.700))
                    sy2 = int(round(h * 0.500))
                    controller.swipe(sx, sy1, sx, sy2, duration_ms=950)
                time.sleep(0.45)

        # Return cleanly to the previous setup page via bottom-left '<<' button (auto-detecting 3-icon vs 1-icon pill)
        self._dismiss_detail_modal(controller, frames[-1] if frames else frame0)
        return self.parse_detail_frames(frames, plan=plan)

    def _dismiss_detail_modal(self, controller: BaseController, frame: np.ndarray) -> None:
        """Close the 基本情報 detail modal via bottom-left '<<' until navigation bar disappears."""
        from demo.maa_bridge.click_zones import sample_point_in_bbox
        from demo.schemas import BoundingBox

        use_humanize = bool(
            getattr(controller, "is_live_controller", False)
            and getattr(getattr(controller, "config", None), "humanize", True)
        )
        back_x, back_y = self._detect_back_button_xy(frame)
        fh, fw = frame.shape[:2]
        for _back_try in range(2):
            if use_humanize:
                rx = max(14, int(round(fw * (26.0 / 720.0))))
                ry = max(12, int(round(fh * (22.0 / 1600.0))))
                back_box = BoundingBox(
                    xmin=max(0, back_x - rx),
                    ymin=max(0, back_y - ry),
                    xmax=min(fw, back_x + rx),
                    ymax=min(fh, back_y + ry),
                )
                bx, by = sample_point_in_bbox(back_box, shape="circle", apply_inset=True, frame_size=(fw, fh))
            else:
                bx, by = back_x, back_y
            controller.click(bx, by)
            time.sleep(1.2)
            after_fr = controller.screencap()
            ah = after_fr.shape[0]
            nav_txt = _clean_ocr_text(self.ocr.recognize_array(after_fr[int(ah * 0.84) : int(ah * 0.91), :]).get("text", ""))
            if "基本情報" not in nav_txt:
                break
            back_x, back_y = self._detect_back_button_xy(after_fr)
