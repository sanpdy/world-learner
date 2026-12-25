"""How everything looks: the colors and the small pictures. All of it is yours to change.

Each letter is a pixel in one of COLORS. A dot is empty, and 1 and 2 are the light and the dark
color of the kingdom that something belongs to.
"""

COLORS = {
    "k": "#2b2430",
    "s": "#e8b48c",
    "S": "#c98f6c",
    "w": "#6e4a2e",
    "W": "#9c6d42",
    "l": "#3f7d3a",
    "L": "#639f45",
    "d": "#2a5834",
    "r": "#85828c",
    "R": "#b7b4bc",
    "b": "#d23b55",
    "y": "#e8c552",
    "Y": "#b98f34",
    "g": "#86b04b",
    "e": "#6d4f37",
    "E": "#80603f",
    "h": "#ffd873",
    "c": "#d9cbb0",
    "C": "#b8a688",
}

PERSON = (
    (".kk..", ".ss..", "1111.", "1121.", ".22..", ".k.k."),
    (".kk..", ".ss..", "1111.", ".121.", ".22..", "k..k."),
    (".kk..", ".ss..", "1111.", "1121.", ".22..", ".kk.."),
)
TREES = (
    (
        "...LL...",
        "..LLll..",
        ".LLllll.",
        ".Llllld.",
        "Llllldld",
        "lllldldd",
        ".ldlddd.",
        "...ww...",
        "...ww...",
    ),
    (
        "...L....",
        "...Ll...",
        "..LLl...",
        "..Llld..",
        ".LLlld..",
        ".Llllld.",
        "LLllldd.",
        "..ldldd.",
        "...ww...",
        "...ww...",
    ),
    ("..LLl..", ".LLlll.", "LLlllld", "Lllldld", ".lldld.", "...w...", "...w..."),
)
SAPLING = (("..L..", ".Ll..", "..w.."),)
BUSH = (("..LLl..", ".LblLl.", "Lllbldl", ".ldlbd."), (".LLl...", "LbLlbl.", "lllldld", ".dbldd."))
BARE = (("..LLl..", ".LllLl.", "Llllldl", ".ldldd."),)
ROCK = ((".RRr..", "RRrrr.", "Rrrrrk", ".rrkk."), ("..RR..", ".RrrR.", "Rrrrrr", "rrrkkk"))
FIELD = (
    ("eEeEeEeE", "EeEeEeEe", "eEeEeEeE", "eeeeeeee", "EeEeEeEe", "eEeEeEeE"),
    ("g.e.g.e.", "EgEeEgEe", "geEeEgeE", "eegeegee", "gEeEgEeE", "eEgEeEgE"),
    ("y.y.y.y.", "YyYyYyYy", "yYyYyYyY", "gygygygy", "YgYgYgYg", "eEeEeEeE"),
)
HOUSE = (
    (
        "....1....",
        "...111...",
        "..11112..",
        ".1111222.",
        "111112222",
        ".ccccccC.",
        ".chccwcC.",
        ".ccccwcC.",
    ),
    (
        "..11111..",
        ".1111122.",
        "111111222",
        "111112222",
        ".ccccccC.",
        ".cwchccC.",
        ".cwccccC.",
    ),
)
HALL = (
    (
        "......k......",
        "......k11....",
        "......k111...",
        "......k......",
        ".....111.....",
        "....11112....",
        "...1111122...",
        "R.R.cccC.R.R.",
        "RRR.chcC.RRr.",
        "Rrr1111222rr.",
        "Rr111112222r.",
        "RrcccccccCCr.",
        "RrchcwwchCCr.",
        "RrcccwwccCCr.",
    ),
)
RUIN = ((".........", "..k......", ".rk..r...", ".Ck.kCr..", "kCCkkrCk."),)

# The light color of each kingdom. The darker one follows from it.
KINGDOMS = ("#d8495f", "#4f8fdc", "#e0b03c", "#9a63cf", "#3fb6a0", "#e27d3a")
