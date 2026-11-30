"""Where each textured surface appears in the hall photos (pixel corners, 900x1600 originals).
Corner order: the face's top-left, top-right, bottom-right, bottom-left as seen from the front.
Indices are positions in order.txt (true capture order differs within a second; see notes)."""

QUADS = {
    # entrance door leaf (east wall), photo 11 = 9.28.59 PM (2)
    "door":        (11, [(55, 165), (645, 255), (632, 1650), (112, 1605)]),
    # bookshelf front (faces +z), photo 4 = 9.28.53 PM
    "shelf":       (4,  [(50, 325), (372, 290), (398, 1200), (100, 1195)]),
    # bed top, head half (photo 1) and foot half (photo 2); far edge = wall
    "bed_head":    (1,  [(40, 1172), (900, 1165), (900, 1600), (40, 1600)]),
    "bed_foot":    (2,  [(0, 1200), (800, 1090), (780, 1600), (0, 1600)]),
    # side table top with its clutter (photo 6); far edge = east wall, left = north
    "table_top":   (6,  [(15, 1075), (795, 1210), (760, 1420), (15, 1330)]),
    # red chowki top (photo 6)
    "stool_top":   (6,  [(120, 1345), (645, 1440), (625, 1600), (25, 1600)]),
    # plastic 3-drawer unit, front + newspapers on top (photo 7)
    "pdrawer":     (7,  [(440, 1300), (700, 1330), (690, 1600), (440, 1600)]),
    "pdrawer_top": (7,  [(455, 1140), (725, 1175), (700, 1320), (445, 1300)]),
    # metal rack front (photo 14), printer front (photo 14)
    "rack":        (14, [(190, 945), (500, 985), (500, 1560), (200, 1540)]),
    "printer":     (14, [(180, 680), (470, 700), (470, 950), (185, 930)]),
    # storage box front (photo 14)
    "box":         (14, [(485, 1040), (900, 1100), (900, 1440), (500, 1320)]),
    # clothes in the niche and the jeans on the opening rod (photo 20)
    "shirts":      (20, [(400, 300), (790, 300), (790, 1110), (400, 1110)]),
    "jeans":       (20, [(0, 100), (385, 100), (385, 1170), (0, 1170)]),
    # chair: red backrest and the clothes on its seat (photo 20)
    "chair_back":  (20, [(225, 1272), (415, 1272), (415, 1395), (225, 1395)]),
    "chair_seat":  (20, [(200, 1400), (600, 1400), (600, 1600), (200, 1600)]),
    # far door at the end of the passage (photo 18) + welcome mat
    "far_door":    (18, [(343, 518), (610, 518), (605, 1245), (350, 1245)]),
    "mat":         (18, [(380, 1295), (510, 1320), (440, 1500), (300, 1460)]),
    # suitcase front (photo 11)
    "suitcase":    (11, [(530, 1410), (760, 1430), (760, 1600), (530, 1600)]),
    # wall fixtures
    "clock":       (1,  [(632, 12), (842, 12), (842, 242), (632, 242)]),
    "switch":      (7,  [(600, 672), (795, 678), (795, 748), (600, 742)]),
    "panel":       (7,  [(660, 133), (780, 133), (772, 303), (662, 303)]),
    "batman":      (48, [(215, 1125), (300, 1125), (300, 1280), (215, 1280)]),
    "wardrobe":    (48, [(0, 870), (900, 870), (900, 1600), (0, 1600)]),
}

# plain colours sampled from flat patches: (photo, x0, y0, x1, y1)
SAMPLES = {
    "wall":     (1, 300, 300, 600, 700),
    "ceiling":  (48, 200, 60, 800, 380),
    "floor":    (18, 520, 1330, 700, 1420),
    "wardrobe": (48, 520, 1350, 880, 1580),
    "door":     (11, 300, 1000, 500, 1300),
    "shelf":    (4, 400, 450, 450, 900),
    "tablecloth": (7, 360, 1360, 430, 1560),
    "pdrawer":  (7, 470, 1450, 640, 1520),
    "cabinet":  (14, 560, 1460, 880, 1590),
    "jar":      (7, 720, 1530, 820, 1600),
    "suitcase": (11, 540, 1500, 640, 1600),
    "pipe":     (22, 210, 470, 300, 500),
    "red_back": (20, 260, 1290, 380, 1380),
    "chair":    (20, 330, 1250, 380, 1262),
    "bedsheet": (1, 420, 1450, 600, 1590),
    "stool":    (6, 200, 1500, 400, 1560),
    "printer":  (14, 330, 830, 420, 880),
    "rack":     (14, 330, 955, 450, 975),
    "box":      (14, 520, 1060, 600, 1100),
    "tube":     (48, 200, 655, 800, 665),
}
