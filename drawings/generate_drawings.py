# -*- coding: utf-8 -*-
"""
半自动红枣去核分级一体机 —— A0 二维工程图纸生成脚本 (Python + ezdxf)

图1 总装配图: 主视图 + 俯视图 + 明细栏 + 技术要求 + 关键尺寸标注 (比例 1:4)
图2 关键机构及零件图: 分级滚筒纵剖面(1:5) + 槽轮机构(1:2)
                     + 曲柄滑块冲核机构(1:2) + 滚筒轴零件图(1:4)

输出: 图1_总装配图.dxf / 图2_关键机构及零件图.dxf
运行: python generate_drawings.py
"""
import math
import ezdxf
from ezdxf.enums import TextEntityAlignment as TA

A0_W, A0_H = 1189.0, 841.0
FRAME = (25.0, 10.0, 1179.0, 831.0)   # 内图框 (左边距25, 其余10)
TB_X, TB_Y, TB_W, TB_H = 999.0, 10.0, 180.0, 56.0  # 标题栏位置(右下)

L_FR, L_VW, L_CL, L_DIM, L_TX, L_TB = "图框", "视图", "中心线", "尺寸", "文字", "表格"


def new_doc():
    doc = ezdxf.new("R2010", setup=True)  # setup 提供 CENTER/DASHED 等线型
    doc.styles.add("GB", font="gbenor.shx", dxfattribs={"bigfont": "gbcbig.shx"})
    doc.header["$INSUNITS"] = 4  # 毫米
    for name, color, lt in [(L_FR, 7, "CONTINUOUS"), (L_VW, 7, "CONTINUOUS"),
                            (L_CL, 1, "CENTER"), (L_DIM, 3, "CONTINUOUS"),
                            (L_TX, 7, "CONTINUOUS"), (L_TB, 7, "CONTINUOUS")]:
        doc.layers.add(name, color=color, linetype=lt)
    for s, fac in [("S2", 2.0), ("S3", 3.0), ("S4", 4.0), ("S5", 5.0)]:
        ds = doc.dimstyles.new(s)
        ds.dxf.dimtxt = 3.5      # 尺寸文字高
        ds.dxf.dimasz = 2.0      # 箭头
        ds.dxf.dimexe = 1.0
        ds.dxf.dimgap = 0.6
        ds.dxf.dimdec = 0
        ds.dxf.dimlfac = fac     # 比例因子: 测量值 x fac = 实际值
        ds.dxf.dimtxsty = "GB"
        ds.dxf.dimtad = 1        # 文字置于尺寸线上方
    return doc


class View:
    """局部视图变换: 真实坐标(mm) -> 图纸坐标(paper mm), s = 比例分母(如 1:s)"""

    def __init__(self, msp, ox, oy, s, dimstyle="S4"):
        self.msp, self.ox, self.oy, self.s, self.ds = msp, ox, oy, s, dimstyle

    def X(self, x): return self.ox + x / self.s
    def Y(self, y): return self.oy + y / self.s

    def line(self, x1, y1, x2, y2, layer=L_VW, lt=None):
        att = {"layer": layer}
        if lt: att["linetype"] = lt
        self.msp.add_line((self.X(x1), self.Y(y1)), (self.X(x2), self.Y(y2)), dxfattribs=att)

    def cl(self, x1, y1, x2, y2):
        self.line(x1, y1, x2, y2, layer=L_CL, lt="CENTER")

    def rect(self, x, y, w, h, layer=L_VW):
        p = [(self.X(x), self.Y(y)), (self.X(x + w), self.Y(y)),
             (self.X(x + w), self.Y(y + h)), (self.X(x), self.Y(y + h))]
        self.msp.add_lwpolyline(p, close=True, dxfattribs={"layer": layer})

    def poly(self, pts, close=True, layer=L_VW):
        p = [(self.X(a), self.Y(b)) for a, b in pts]
        self.msp.add_lwpolyline(p, close=close, dxfattribs={"layer": layer})

    def circle(self, cx, cy, r, layer=L_VW):
        self.msp.add_circle((self.X(cx), self.Y(cy)), r / self.s, dxfattribs={"layer": layer})

    def arc(self, cx, cy, r, a1, a2, layer=L_VW):
        self.msp.add_arc((self.X(cx), self.Y(cy)), r / self.s, a1, a2, dxfattribs={"layer": layer})

    def ellipse(self, cx, cy, rx, ry, layer=L_VW):
        self.msp.add_ellipse((self.X(cx), self.Y(cy)), major_axis=(rx / self.s, 0),
                             ratio=ry / rx, dxfattribs={"layer": layer})

    def text(self, s, x, y, h=3.5, align=TA.MIDDLE_CENTER, layer=L_TX):
        t = self.msp.add_text(s, dxfattribs={"style": "GB", "height": h, "layer": layer})
        t.set_placement((self.X(x), self.Y(y)), align=align)

    def dim_h(self, x1, x2, y_pt, y_line, text=None):
        d = self.msp.add_linear_dim(
            base=(self.X((x1 + x2) / 2), self.Y(y_line)),
            p1=(self.X(x1), self.Y(y_pt)), p2=(self.X(x2), self.Y(y_pt)),
            angle=0, text=text, dimstyle=self.ds, dxfattribs={"layer": L_DIM})
        d.render()

    def dim_v(self, y1, y2, x_pt, x_line, text=None):
        d = self.msp.add_linear_dim(
            base=(self.X(x_line), self.Y((y1 + y2) / 2)),
            p1=(self.X(x_pt), self.Y(y1)), p2=(self.X(x_pt), self.Y(y2)),
            angle=90, text=text, dimstyle=self.ds, dxfattribs={"layer": L_DIM})
        d.render()

    def leader(self, x1, y1, x2, y2, s, h=3.5):
        """简单引线 + 文字 (文字在末端右侧)"""
        self.line(x1, y1, x2, y2, layer=L_DIM)
        self.text(s, x2 + 0.8 * self.s, y2, h=h, align=TA.MIDDLE_LEFT)


def balloon(msp, x, y, num):
    """明细栏序号气泡"""
    msp.add_circle((x, y), 6, dxfattribs={"layer": L_TB})
    t = msp.add_text(str(num), dxfattribs={"style": "GB", "height": 3.5, "layer": L_TX})
    t.set_placement((x, y), align=TA.MIDDLE_CENTER)


# ---------------- 图框 / 标题栏 / 明细栏 / 技术要求 ----------------

def draw_frame(msp):
    msp.add_lwpolyline([(0, 0), (A0_W, 0), (A0_W, A0_H), (0, A0_H)], close=True,
                       dxfattribs={"layer": L_FR, "const_width": 0.4})
    x0, y0, x1, y1 = FRAME
    msp.add_lwpolyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], close=True,
                       dxfattribs={"layer": L_FR, "const_width": 0.7})


def draw_title_block(msp, name, scale, code):
    x0, y0 = TB_X, TB_Y
    def vl(x, ya, yb): msp.add_line((x, ya), (x, yb), dxfattribs={"layer": L_TB})
    def hl(y, xa, xb): msp.add_line((xa, y), (xb, y), dxfattribs={"layer": L_TB})
    def txt(s, cx, cy, h=3.5):
        t = msp.add_text(s, dxfattribs={"style": "GB", "height": h, "layer": L_TX})
        t.set_placement((cx, cy), align=TA.MIDDLE_CENTER)

    msp.add_lwpolyline([(x0, y0), (x0 + TB_W, y0), (x0 + TB_W, y0 + TB_H), (x0, y0 + TB_H)],
                       close=True, dxfattribs={"layer": L_TB, "const_width": 0.7})
    # 第1行(顶): 图名
    hl(y0 + 16, x0, x0 + TB_W)
    txt(name, x0 + TB_W / 2, y0 + 8, h=5)
    # 第2行: 图号 / 比例 / 图幅 / 重量
    hl(y0 + 30, x0, x0 + TB_W)
    for x in (x0 + 50, x0 + 90, x0 + 130):
        vl(x, y0 + 16, y0 + 30)
    for cx, s in [(x0 + 25, code), (x0 + 70, scale), (x0 + 110, "A0"), (x0 + 150, "~35kg")]:
        txt(s, cx, y0 + 23, h=3.5)
    # 第3行: 设计/制图/审核/批准
    hl(y0 + 43, x0, x0 + TB_W)
    for x in (x0 + 45, x0 + 90, x0 + 135):
        vl(x, y0 + 30, y0 + 43)
    for cx, s in [(x0 + 22, "设计"), (x0 + 67, "制图"), (x0 + 112, "审核"), (x0 + 157, "批准")]:
        txt(s, cx, y0 + 36.5, h=3)
    # 第4行: 单位 + 日期
    txt("QinZi-guy  机械设计", x0 + 90, y0 + 49.5, h=4)
    vl(x0 + 135, y0 + 43, y0 + 56)
    txt("2026-12", x0 + 157, y0 + 49.5, h=3)


BOM_ITEMS = [
    ("1",  "ZJ-01",         "轴承座",              "2",  "HT200",   ""),
    ("2",  "GB/T 276-2013", "调心球轴承 2208",     "2",  "-",       "外购"),
    ("3",  "ZJ-02",         "分级滚筒筒体",        "1",  "Q235-A",  ""),
    ("4",  "ZJ-03",         "筛孔板(d22/d26/d30)", "3",  "Q235-A",  "孔口倒圆R1.5"),
    ("5",  "ZJ-04",         "滚筒轴",              "1",  "45",      "调质"),
    ("6",  "ZJ-05",         "槽轮(z=4)",           "1",  "45",      ""),
    ("7",  "ZJ-06",         "拨盘",                "1",  "45",      ""),
    ("8",  "ZJ-07",         "曲柄",                "1",  "45",      ""),
    ("9",  "ZJ-08",         "连杆",                "1",  "45",      ""),
    ("10", "ZJ-09",         "冲针(d8)",            "1",  "T10",     "淬火HRC50"),
    ("11", "ZJ-10",         "冲针导向套",          "1",  "40Cr",    ""),
    ("12", "ZJ-11",         "机架",                "1",  "型钢焊接", ""),
    ("13", "BLY12-23",      "摆线针轮减速器i=23",  "1",  "-",       "外购"),
    ("14", "Y802-4",        "电机0.75kW 1390r/min","1",  "-",       "外购"),
]


def draw_bom(msp, items):
    """明细栏: 标题栏正上方, 表头在顶部, 序号自下而上"""
    cols = [8, 35, 50, 8, 30, 12, 12, 25]  # 合计180
    heads = ["序号", "代号", "名称", "数量", "材料", "单重", "总重", "备注"]
    n = len(items)
    top = TB_Y + TB_H + 7 * (n + 1)   # 表头顶边
    x0 = TB_X
    def vl(x, ya, yb): msp.add_line((x, ya), (x, yb), dxfattribs={"layer": L_TB})
    def hl(y): msp.add_line((x0, y), (x0 + 180, y), dxfattribs={"layer": L_TB})
    def txt(s, cx, cy, h=3):
        t = msp.add_text(s, dxfattribs={"style": "GB", "height": h, "layer": L_TX})
        t.set_placement((cx, cy), align=TA.MIDDLE_CENTER)

    xs = [x0]
    for w in cols: xs.append(xs[-1] + w)
    msp.add_lwpolyline([(x0, top - 7 * (n + 1)), (x0 + 180, top - 7 * (n + 1)),
                        (x0 + 180, top), (x0, top)], close=True,
                       dxfattribs={"layer": L_TB})
    for y in range(int(top) - 7, int(top) - 7 * (n + 1), -7):
        hl(y)
    for x in xs[1:-1]:
        vl(x, top - 7 * (n + 1), top)
    for cx, head in zip([(a + b) / 2 for a, b in zip(xs, xs[1:])], heads):
        txt(head, cx, top - 3.5, h=3.5)
    for i, item in enumerate(items):
        y = top - 7 * (i + 2) + 3.5          # 序号自下而上: 第i项
        row = items[n - 1 - i]               # 底部是第1项
        for cx, s in zip([(a + b) / 2 for a, b in zip(xs, xs[1:])], row):
            txt(s, cx, y, h=3)


def draw_tech_req(msp, x, y_top, title, lines, lw=6.5, lh=5.5):
    t = msp.add_text(title, dxfattribs={"style": "GB", "height": 5, "layer": L_TX})
    t.set_placement((x, y_top), align=TA.MIDDLE_LEFT)
    y = y_top - lw
    for s in lines:
        t = msp.add_text(s, dxfattribs={"style": "GB", "height": 3.5, "layer": L_TX})
        t.set_placement((x + 5, y), align=TA.MIDDLE_LEFT)
        y -= lh


# ================= 图 1 总装配图 =================

def draw_main_view(v):
    """主视图: 真实坐标 x 0..2800 (进料端->出料端), y 0..1500"""
    # ---- 机架 ----
    v.rect(0, 0, 2800, 120)                 # 底座
    v.rect(800, 120, 100, 780)              # 左立柱(支承滚筒轴)
    v.rect(2550, 120, 100, 780)             # 右立柱
    v.rect(2650, 120, 80, 1300)             # 冲核工位立柱
    v.line(100, 120, 750, 120)
    v.line(950, 120, 2500, 120)
    # ---- 分级滚筒 ----
    v.rect(790, 590, 20, 620)               # 左端法兰
    v.rect(2590, 590, 20, 620)              # 右端法兰
    v.line(810, 600, 2590, 600)
    v.line(810, 1200, 2590, 1200)
    v.line(1400, 600, 1400, 1200)           # 三段分界
    v.line(2000, 600, 2000, 1200)
    v.cl(700, 900, 2700, 900)
    v.text("分级滚筒 d600x1800  n=12r/min  倾角3°", 1700, 1250, h=4)
    # ---- 进料斗 ----
    v.poly([(850, 1500), (1150, 1500), (1090, 1330), (910, 1330)])
    v.rect(950, 1200, 100, 130)
    v.text("进料斗(人工上料)", 700, 1470, h=4)
    # ---- 三组集料斗 + 出料槽 ----
    for cx in (1200, 1800, 2400):
        v.poly([(cx - 150, 580), (cx + 150, 580), (cx + 60, 470), (cx - 60, 470)])
        v.rect(cx - 35, 260, 70, 210)
        v.rect(cx - 70, 220, 140, 40)
    for cx, s in [(1200, "小枣出料"), (1800, "中枣出料"), (2400, "大枣出料")]:
        v.text(s, cx, 180, h=3.5)
    # ---- 大枣末端出料滑道 ----
    v.line(2600, 620, 2740, 420)
    v.line(2740, 420, 2740, 300)
    # ---- 冲核机构 (曲柄滑块, 立式) ----
    v.circle(2700, 1400, 30)                # 曲柄
    v.cl(2650, 1400, 2750, 1400)
    v.cl(2700, 1350, 2700, 1450)
    v.line(2700, 1400, 2700, 1370)
    v.circle(2700, 1370, 6)                 # 曲柄销
    v.line(2700, 1370, 2700, 1130)          # 连杆
    v.rect(2670, 1105, 60, 50)              # 滑块
    v.rect(2685, 880, 30, 70)               # 导向套
    v.rect(2696, 290, 8, 600)               # 冲针
    v.rect(2640, 240, 120, 20)              # 工作台
    v.ellipse(2700, 262, 15, 12)            # 待冲核红枣
    v.text("曲柄滑块冲核机构", 2920, 1300, h=4)
    v.leader(2698, 500, 2800, 430, "冲针d8  行程60")
    # ---- 电机 / 减速器 / 分配轴 ----
    v.rect(1900, 120, 240, 160)             # 电机
    v.rect(2140, 120, 150, 160)             # 减速器
    v.line(2290, 200, 2650, 200, lt="DASHED")
    v.text("电机Y802-4 0.75kW", 2020, 330, h=3.5)
    v.text("减速器BLY12 i=23", 2215, 330, h=3.5)
    v.text("分配轴 60r/min(槽轮+曲柄同轴)", 2470, 150, h=3.5)
    v.line(2290, 900, 2550, 900, lt="DASHED")
    v.text("链传动i=5至滚筒", 2420, 960, h=3.5)
    # ---- 关键尺寸 ----
    v.dim_h(0, 2800, 0, -90, "2800")
    v.dim_v(0, 1500, 2800, 2880, "1500")
    v.dim_v(0, 900, 810, 700, "900")
    v.leader(1000, 1150, 880, 1240, "d600")
    # ---- 序号气泡 ----
    balloon(v.msp, v.X(860), v.Y(980), 1)   # 轴承座(示意)
    balloon(v.msp, v.X(1700), v.Y(1240), 3)
    balloon(v.msp, v.X(1500), v.Y(640), 4)
    balloon(v.msp, v.X(870), v.Y(820), 5)
    balloon(v.msp, v.X(2720), v.Y(950), 10)
    balloon(v.msp, v.X(2020), v.Y(200), 14)
    balloon(v.msp, v.X(2215), v.Y(200), 13)


def draw_top_view(v):
    """俯视图: 真实坐标 x 0..2800, y 0..950"""
    v.rect(0, 0, 2800, 950, layer=L_VW)
    # 滚筒俯视外形
    v.rect(790, 165, 20, 620)
    v.rect(2590, 165, 20, 620)
    v.line(810, 175, 2590, 175)
    v.line(810, 775, 2590, 775)
    v.line(1400, 175, 1400, 775)
    v.line(2000, 175, 2000, 775)
    v.cl(700, 475, 2700, 475)
    # 筛孔示意 (三段, 正三角布置节距36)
    for seg_x0, r in [(900, 11), (1500, 13), (2100, 15)]:
        for row in range(4):
            y = 250 + row * 120
            xoff = 36 if row % 2 else 0
            for col in range(5):
                cx = seg_x0 + col * 72 + xoff
                if cx < seg_x0 + 400:
                    v.circle(cx, y, r)
    # 进料口
    v.rect(920, 400, 160, 150)
    v.text("进料口", 1000, 830, h=3.5)
    # 三段名称
    for cx, s in [(1100, "小枣段 d22"), (1700, "中枣段 d26"), (2300, "大枣段 d30")]:
        v.text(s, cx, 810, h=4)
    # 集料槽
    for cx in (1200, 1800, 2400):
        v.rect(cx - 100, 40, 200, 125)
    for cx, s in [(1200, "小"), (1800, "中"), (2400, "大")]:
        v.text(s, cx, 100, h=4)
    # 冲核台
    v.rect(2650, 400, 100, 150)
    v.text("冲核工位", 2700, 830, h=3.5)
    # 传动
    v.rect(1950, 30, 240, 110)
    v.rect(2190, 30, 150, 110)
    # 尺寸
    v.dim_h(0, 2800, 950, 1040, "2800")
    v.dim_v(0, 950, 0, -80, "950")
    v.dim_h(810, 2590, 775, 870, "1800")
    for i, xa in enumerate((810, 1400, 2000)):
        v.dim_h(xa, xa + 590, 775, 830, "600" if i else "600")


def figure1():
    doc = new_doc()
    msp = doc.modelspace()
    draw_frame(msp)
    # 主视图 1:4
    v1 = View(msp, ox=60, oy=390, s=4, dimstyle="S4")
    draw_main_view(v1)
    t = msp.add_text("主视图  1:4", dxfattribs={"style": "GB", "height": 5, "layer": L_TX})
    t.set_placement((v1.X(1400), v1.Y(-200)), align=TA.MIDDLE_CENTER)
    # 俯视图 1:4
    v2 = View(msp, ox=60, oy=60, s=4, dimstyle="S4")
    draw_top_view(v2)
    t = msp.add_text("俯视图  1:4", dxfattribs={"style": "GB", "height": 5, "layer": L_TX})
    t.set_placement((v2.X(1400), v2.Y(-110)), align=TA.MIDDLE_CENTER)
    # 技术要求
    draw_tech_req(msp, 40, 800, "技术要求", [
        "1. 装配前所有零件清洗去毛刺, 配合面涂润滑脂;",
        "2. 滚筒轴线倾角 3°±0.5°, 滚筒径向圆跳动 ≤1.5 mm;",
        "3. 筛孔板三段孔径 d22/d26/d30, 孔口倒圆 R1.5, 防伤枣皮;",
        "4. 冲针与导向套配合 H8/f7, 行程 60 mm, 冲核须在槽轮停歇期完成;",
        "5. 轴承填注 ZL-3 锂基脂, 减速器注 L-CKC220 齿轮油;",
        "6. 空载试车 30 min 后负载试车, 各运动件无卡滞、无异响;",
        "7. 外露转动部位加防护罩, 电机接地保护。",
    ])
    # 生产能力说明(右上)
    draw_tech_req(msp, 800, 800, "主要技术参数", [
        "生产能力: 60 枚/min (~18 kg/h);",
        "分级: 小18~22 / 中22~26 / 大26~30 mm;",
        "滚筒: d600x1800, 12 r/min, 倾角 3°;",
        "槽轮机构: 4槽单销, 拨盘 60 r/min;",
        "冲核: 曲柄R30, 连杆240, 冲针d8, 行程60;",
        "电机: Y802-4, 0.75 kW, 1390 r/min。",
    ], lw=7, lh=6)
    draw_bom(msp, BOM_ITEMS)
    draw_title_block(msp, "半自动红枣去核分级一体机 总装配图", "1:4", "ZT-01")
    doc.saveas("图1_总装配图.dxf")
    return doc


# ================= 图 2 关键机构及零件图 =================

def zone_border(msp, x0, y0, x1, y1, title):
    msp.add_lwpolyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], close=True,
                       dxfattribs={"layer": L_TB})
    t = msp.add_text(title, dxfattribs={"style": "GB", "height": 4.5, "layer": L_TX})
    t.set_placement((x0 + 10, y0 + 10), align=TA.MIDDLE_LEFT)


def draw_drum_section(v):
    """分级滚筒纵剖面: 真实坐标 x 0..1800 (滚筒长), y -150..700"""
    # 筒壁 (t=4): 上壁 y596..600, 下壁 y0..4
    v.line(0, 600, 1800, 600)
    v.line(0, 596, 1800, 596)
    v.line(0, 4, 1800, 4)
    v.line(0, 0, 1800, 0)
    v.line(0, 600, 0, 0)
    v.line(1800, 600, 1800, 0)
    # 筛孔 (上、下壁) 正三角节距36
    for seg_x0, r in [(60, 11), (660, 13), (1260, 15)]:
        for row in range(2):
            y = 598 if row == 0 else 2
            xoff = 36 if row else 0
            for col in range(6):
                v.circle(seg_x0 + col * 72 + xoff, y, r)
    # 端辐板 (连接轴与筒壁)
    v.rect(0, 330, 30, 266)
    v.rect(1770, 330, 30, 266)
    # 滚筒轴 (d60, 贯穿)
    v.rect(-120, 270, 2040, 60)
    v.cl(-320, 300, 2000, 300)
    # 轴承座 (两端)
    v.rect(-280, 150, 160, 300)
    v.circle(-200, 300, 55)
    v.rect(1920, 150, 160, 300)
    v.circle(2000, 300, 55)
    # 支腿
    v.rect(-260, 0, 120, 150)
    v.rect(1940, 0, 120, 150)
    # 尺寸标注
    v.dim_v(0, 600, 0, -320, "%%c600")
    v.dim_h(0, 1800, 600, 700, "1800")
    v.dim_h(0, 600, 600, 650, "600")
    v.dim_h(600, 1200, 600, 650, "600")
    v.dim_h(1200, 1800, 600, 650, "600")
    v.leader(170, 598, 120, 680, "8-%%c22")
    v.leader(770, 598, 700, 680, "8-%%c26")
    v.leader(1330, 598, 1260, 680, "8-%%c30")
    v.leader(900, 2, 980, -80, "壁厚 t=4")
    v.leader(960, 300, 1050, 400, "滚筒轴 %%c60, 45钢调质")
    v.text("小枣段", 300, -40, h=4)
    v.text("中枣段", 900, -40, h=4)
    v.text("大枣段", 1500, -40, h=4)


def draw_geneva(v):
    """槽轮机构: 槽轮中心 (0,160) r80, 拨盘中心 (120,160) r100, 单销 d20"""
    cx, cy, cz = 0, 160, 120
    # 槽轮
    v.circle(cx, cy, 80)
    v.circle(cx, cy, 25)                     # 轮毂
    for ang in (45, 135, 225, 315):
        a = math.radians(ang)
        dx, dy = math.cos(a), math.sin(a)
        px, py = -dy, dx                     # 垂直方向(槽宽半宽10)
        r1, r2 = 20, 88
        v.line(cx + px * 10 + dx * r1, cy + py * 10 + dy * r1,
               cx + px * 10 + dx * r2, cy + py * 10 + dy * r2)
        v.line(cx - px * 10 + dx * r1, cy - py * 10 + dy * r1,
               cx - px * 10 + dx * r2, cy - py * 10 + dy * r2)
        v.arc(cx + dx * r1, cy + dy * r1, 10, 0, 360)
    # 拨盘 + 圆销
    v.circle(cz, cy, 100)
    v.circle(cz, cy, 25)
    v.line(cz, cy, cz - 100, cy)
    v.circle(cz - 100, cy, 10)               # 圆销 d20
    # 中心线与尺寸
    v.cl(cx - 120, cy, cz + 120, cy)
    v.cl(cx, cy - 110, cx, cy + 110)
    v.cl(cz, cy - 110, cz, cy + 110)
    v.dim_h(cx, cz, cy, cy - 130, "中心距 120")
    v.leader(80 * 0.7071, cy + 80 * 0.7071, 40, cy + 130, "槽轮 %%c160  z=4")
    v.leader(cz + 100 * 0.5, cy + 100 * 0.866, cz + 60, cy + 120, "拨盘 %%c200")
    v.leader(cz - 100, cy + 10, cz - 40, cy + 60, "圆销 %%c20")
    v.text("槽轮每次转位 90°, 运动系数 τ=(z-2)/2z=0.5", 120, -60, h=3.5)


def draw_crank_slider(v):
    """曲柄滑块冲核机构: 曲柄R30, 连杆240, 冲针d8, 行程60"""
    cx, cy = 180, 150
    # 曲柄
    v.circle(cx, cy, 30)
    v.cl(cx - 50, cy, cx + 50, cy)
    v.cl(cx, cy - 50, cx, cy + 60)
    v.line(cx, cy, cx, cy + 30)
    v.circle(cx, cy + 30, 6)                 # 曲柄销 (上止点)
    v.circle(cx, cy, 8)                      # 曲柄轴
    # 连杆 -> 滑块 (λ=0.125)
    v.line(cx, cy + 30, 418, 150)
    v.rect(398, 135, 40, 30)                 # 滑块
    v.rect(403, 80, 30, 50)                  # 导向套
    v.rect(414, 20, 8, 110)                  # 冲针
    v.line(380, 0, 470, 0)                   # 工作台
    v.ellipse(418, 12, 12, 10)               # 红枣
    v.cl(418, -20, 418, 190)
    # 尺寸
    v.leader(cx, cy + 30, cx - 60, cy + 60, "曲柄 R30")
    v.leader(cx + 8, cy + 32, cx + 60, cy + 90, "连杆 L=240")
    v.leader(416, 100, 340, 120, "导向套 40Cr")
    v.leader(414, 40, 350, 20, "冲针 %%c8, T10")
    v.dim_v(40, 100, 460, 490, "行程 H=60")
    v.dim_h(cx, 418, 0, -60, "R+L 投影 238")
    v.text("λ=R/L=0.125, 滑块运动近似简谐", 260, -110, h=3.5)


def draw_shaft(v):
    """滚筒轴零件图: 真实坐标 x 0..2000 (中段断开画法), y 轴线为 y=0"""
    segs = [(0, 80, 40), (80, 110, 50), (110, 850, 55),
            (1150, 1890, 55), (1890, 1920, 50), (1920, 2000, 40)]
    for x1, x2, d in segs:
        v.rect(x1, -d / 2, x2 - x1, d)
    # 台阶过渡线
    for x, d1, d2 in [(80, 40, 50), (110, 50, 55), (1890, 55, 50), (1920, 50, 40)]:
        pass  # rect 已闭合出边
    # 断开符号 (波浪折线简化为双斜线)
    for x in (850, 1150):
        v.line(x, -40, x - 12, 40)
        v.line(x + 12, -40, x, 40)
    # 键槽 (两端轴伸)
    v.rect(15, 12, 50, 8)
    v.rect(1935, 12, 50, 8)
    v.cl(-40, 0, 2040, 0)
    # 尺寸
    v.dim_h(0, 2000, 0, 100, "2000")
    v.dim_h(0, 80, 20, 60, "80")
    v.dim_h(80, 110, 25, 75, "30")
    v.leader(40, 20, -30, 80, "%%c40 k6 (链轮轴伸)")
    v.leader(95, 25, 40, 110, "%%c50 (轴承位)")
    v.leader(600, 27.5, 700, 120, "%%c55 (轴身)")
    v.leader(1960, 20, 1900, 80, "%%c40 k6")
    v.leader(40, 20, 120, -80, "键槽 12x50 (GB/T 1096)")
    v.text("45钢, 调质 HB220~250, 允许用断开画法", 1000, -130, h=3.5)


def figure2():
    doc = new_doc()
    msp = doc.modelspace()
    draw_frame(msp)
    zone_border(msp, 40, 430, 570, 810, "(A) 分级滚筒纵剖面  1:5")
    va = View(msp, ox=125, oy=490, s=5, dimstyle="S5")
    draw_drum_section(va)
    zone_border(msp, 610, 430, 1145, 810, "(B) 槽轮间歇送料机构  1:2")
    vb = View(msp, ox=837, oy=560, s=2, dimstyle="S2")
    draw_geneva(vb)
    zone_border(msp, 40, 60, 570, 400, "(C) 曲柄滑块冲核机构  1:2")
    vc = View(msp, ox=175, oy=80, s=2, dimstyle="S2")
    draw_crank_slider(vc)
    zone_border(msp, 610, 60, 1145, 400, "(D) 滚筒轴零件图  材料45  1:4")
    vd = View(msp, ox=627, oy=100, s=4, dimstyle="S4")
    draw_shaft(vd)
    draw_tech_req(msp, 800, 800, "说明", [
        "1. 本图为关键机构及零件示意详图;",
        "2. 未注倒角 C1, 未注圆角 R3;",
        "3. 未注线性公差按 GB/T 1804-m;",
        "4. 滚筒轴轴承位尺寸公差 k6,",
        "   冲针与导向套配合 H8/f7;",
        "5. 筛孔板孔口倒圆 R1.5。",
    ], lw=7, lh=6)
    draw_title_block(msp, "关键机构及零件图", "如图", "ZJ-00")
    doc.saveas("图2_关键机构及零件图.dxf")
    return doc


if __name__ == "__main__":
    import os
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    d1 = figure1()
    d2 = figure2()
    for f in ("图1_总装配图.dxf", "图2_关键机构及零件图.dxf"):
        print("OK:", f, os.path.getsize(f), "bytes")
