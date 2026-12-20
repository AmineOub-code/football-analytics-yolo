"""Class ids shared across the package.

The order matches the Roboflow ``football-players-detection`` dataset, so a model
fine-tuned on it needs no remapping. COCO models are remapped by class name.
"""

BALL, GOALKEEPER, PLAYER, REFEREE = 0, 1, 2, 3

CLASS_NAMES = {BALL: "ball", GOALKEEPER: "goalkeeper", PLAYER: "player", REFEREE: "referee"}

COCO_PERSON, COCO_SPORTS_BALL = 0, 32

# Model class name (lower-case) -> internal class id. Covers COCO and football datasets.
NAME_TO_CLASS = {
    "ball": BALL,
    "sports ball": BALL,
    "football": BALL,
    "goalkeeper": GOALKEEPER,
    "goalie": GOALKEEPER,
    "player": PLAYER,
    "person": PLAYER,
    "referee": REFEREE,
}

PEOPLE_CLASSES = (GOALKEEPER, PLAYER, REFEREE)
