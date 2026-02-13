import csv
import numpy as np

#stores the most common japanese names. Used for first iteration.
japanese_names = ["takashi", "mitsuharu", "yamaha", "kurohiko", "yamada", "nakasawa", "nagata"]

japanese_prefixes = (
    "yama", "taka", "naka", "hira", "miya", "kawa", "ishi", "oka",
    "fuku", "sato", "kato", "ito", "mori", "uchi", "kuri", "tsu",
    "aoki", "endo", "kan", "kiku", "kishi", "koba", "mae", "mino",
    "ono", "saka", "shiba", "sugi", "tera", "tomi", "ue", "wata",
    "yoshi", "asa", "chiba", "eguchi", "hoshi", "inoue", "kamata",
    "kiryu", "kumagai", "masu", "nagano", "ogawa", "sakuma",
    "tokunaga", "yokota"
)


japanese_suffixes = (
    "moto", "kawa", "gawa", "ta", "da", "yama", "shima", "jima",
    "saki", "zaki", "hashi", "bashi", "naka", "mura", "hara",
    "tani", "ishi", "oka", "sawa", "zawa", "no", "kuchi",
    "guchi", "mori", "oka", "mi", "e", "bayashi", "hayashi",
    "matsu", "zono", "oka", "sei", "kawa", "tomi", "zaki",
    "zumi", "tomi", "sato", "kawa", "kane", "kubo", "sugi",
    "shiro", "maru"
)


def predict_Japanese(name):
    name = name.lower()
    if name in japanese_names:
        return True
    if name.startswith(japanese_prefixes):
        return True
    if name.endswith(japanese_suffixes):
        return True
    return False


with open("japanese_names.csv", "r") as infile, \
     open("japanese_predictions_2.csv", "w", newline="") as outfile:

    reader = csv.reader(infile)
    writer = csv.writer(outfile)

    for row in reader:
        surname = row[0].strip() #accounts for whitespace.
        prediction = predict_Japanese(surname)
        writer.writerow([surname, prediction])
