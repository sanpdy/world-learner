"""Names, and the sentences in which the world tells what happens."""

_TITLES = """
Arvell Brimhold Caldor Dunmere Eskaria Fenwick Galdren Harrowby Istvale Jorund Keldaran Lormere
Mistral Norhaven Oakreach Pellham Quorin Ravenna Silverby Tarrow Umberton Valdris Westmark
Yarrow Zephyra Ashford Belmora Corvane Drakmoor Elderon Farrow Greywater Hollin Ironmoor Juniper
Kestrel Larkhill Marrowin Nettlebed Ostermark Pinewatch Redwater Sandrel Thornwall Undermere
Vexley Wyndham Yewdale Zorren Amberfell Briarwood Coldharbor Dawnmere Emberlyn Foxglen Goldcrest
Highmoor Ivory Kingsley Lowenna
"""
TITLES = tuple(_TITLES.split())
_NAMES = """
Ada Alric Anwen Aric Asa Bela Beric Bram Bryn Cael Calla Cedra Corin Dagny Dara Doran Edda Eirik
Elke Emrys Enid Faren Fenna Finn Freya Garrik Gerda Gwen Hale Hanna Hedda Hugo Ida Ilse Ingrid
Ivo Jaro Joss Juna Kara Kell Kira Lars Leif Lena Linnea Lorn Maeve Magnus Mara Merrick Mila
Nadia Nessa Nils Nora Odin Olga Orin Osric Petra Pia Quill Ragna Rhea Roan Rolf Runa Saga Selma
Sigrid Silas Sorin Sten Sunna Tarek Tess Thora Tilda Toren Ulf Una Vala Vera Viggo Wanda Wren
Yara Yorick Zelda Zora Aldis Boreas Ciran Delphe Esme Fiora Gideon Hester Isolde Jory Katla
Lucan Morwen Neve Oswin Perrin Rowan Signy Tamsin
"""
NAMES = tuple(_NAMES.split())
_FAMILIES = """
Alder Ashby Barrow Birch Blackwood Brand Brook Carrow Cole Crane Dale Drake Elm Fairfax Fell Fern
Finch Flint Frost Garrow Grove Harrow Hart Hawke Heath Holt Hunter Keane Lark Locke March Marsh
Mercer Moss North Oakes Pike Quince Reed Rook Sable Stone Storm Swift Thorne Vale Winter Wolfe
"""
FAMILIES = tuple(_FAMILIES.split())
FOLKS = ("Meadowfolk", "Woodfolk", "Hillfolk", "Dunefolk")
TECHNIQUES = ("tools", "farming", "masonry", "iron", "sailing", "medicine")
FOCUS = ("food", "building", "knowledge", "war")
RATIONS = ("lean", "fair", "plenty")
STANCES = ("peace", "alliance", "war")

(FOUNDED, FELL, WAR, PEACE, ALLIED, LEARNED, CROWNED, REVOLT, PLAGUE) = range(9)
NEWS = ("founded", "fell", "war", "peace", "alliance", "learned", "crowned", "revolt", "plague")

(BORN, WED, FRIENDS, RIVALS, WIDOWED, DIED) = range(6)
DEEDS = ("born", "wedding", "friends", "rivals", "widowed", "died")
(FEUD, TRUCE, ENDED) = range(3)
SAGAS = ("feud", "truce", "ended")


def sentence(news: int, who: str, other: str, technique: str, person: str) -> str:
    return (
        f"{who} is founded",
        f"{who} falls to {other}" if other else f"{who} is abandoned",
        f"{who} declares war on {other}",
        f"{who} and {other} make peace",
        f"{who} and {other} become allies",
        f"{who} learns {technique}",
        f"{person} inherits the crown of {who}"
        if other
        else f"{person} is crowned in {who}, the first of a new house",
        f"{who} breaks away from {other}",
        f"A plague breaks out in {who}",
    )[news]


def deed(what: int, who: str, other: str, second: str) -> str:
    """`second` is the other parent of a child, if there is one."""
    return (
        f"{who} is born to {other}" + (f" and {second}" if second else ""),
        f"{who} and {other} marry",
        f"{who} becomes friends with {other}",
        f"{who} cannot stand {other} any more",
        f"{who} loses {other}",
        f"{who} is killed by {other}" if other else f"{who} dies",
    )[what]


def saga(what: int, family: str, other: str) -> str:
    return (
        f"A feud begins between the families {family} and {other}",
        f"The families {family} and {other} end their feud",
        f"The family {family} dies out",
    )[what]
