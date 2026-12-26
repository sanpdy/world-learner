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
FOLKS = ("Meadowfolk", "Woodfolk", "Hillfolk", "Dunefolk")
TECHNIQUES = ("tools", "farming", "masonry", "iron", "sailing", "medicine")
FOCUS = ("food", "building", "knowledge", "war")
RATIONS = ("lean", "fair", "plenty")
STANCES = ("peace", "alliance", "war")

(FOUNDED, FELL, WAR, PEACE, ALLIED, LEARNED, CROWNED, REVOLT, PLAGUE) = range(9)
NEWS = ("founded", "fell", "war", "peace", "alliance", "learned", "crowned", "revolt", "plague")


def sentence(news: int, who: str, other: str, technique: str, person: str) -> str:
    return (
        f"{who} is founded",
        f"{who} falls to {other}" if other else f"{who} is abandoned",
        f"{who} declares war on {other}",
        f"{who} and {other} make peace",
        f"{who} and {other} become allies",
        f"{who} learns {technique}",
        f"{person} is crowned in {who}",
        f"{who} breaks away from {other}",
        f"A plague breaks out in {who}",
    )[news]
