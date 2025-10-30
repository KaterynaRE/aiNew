import csv
import os
import random
import numpy as np
import pandas as pd
from pandas import DataFrame
import glob
from tqdm import tqdm
import librosa
from librosa.util import example_info

def clean_text(text: str) -> str:
    # joki Linux Сі ХIХ
    import re
    text = text.lower()
    # Залишити тільки букви, апостроф і пробіли
    # text = re.sub(r"[^а-щьюяґєіїa-z0-9'՚`’\-\s]", "", text)
    # Видалити символи
    text = re.sub(r"[,.!?:;_́«»“”„…\"]", "", text)
    text = re.sub(r"[`՚’]", "'", text)
    text = re.sub(r"[–—−‒]", "-", text)
    text = re.sub(r"\s-\s", " ", text)
    text = re.sub(r"-\s", " ", text)
    text = re.sub(r"\s-", " ", text)
    text = re.sub(r"joki", "йокі", text)
    text = re.sub(r"linux", "лінукс", text)
    text = re.sub(r"ci", "сі", text)
    text = re.sub(r"xix", "дев’ятнадцяте", text)
    #
    text = re.sub(r"a", "а", text)
    text = re.sub(r"c", "с", text)
    text = re.sub(r"e", "е", text)
    text = re.sub(r"i", "і", text)
    text = re.sub(r"m", "м", text)
    text = re.sub(r"o", "о", text)
    text = re.sub(r"p", "р", text)
    text = re.sub(r"x", "х", text)
    text = re.sub(r"y", "у", text)
    text = re.sub(r"ы", "и", text)
    # Прибрати зайві пробіли
    text = re.sub(r"\s+", " ", text).strip()
    return text

#Обробка аудіо і текстів
# def load_tsv(tsv_path:str, example_count: int):
def load_tsv(tsv_path:str, data_path: str, example_count: int):
    #read tsv file в об'єкт DataFrame
    # df = pd.read_csv(tsv_path, sep='\t')
    df = pd.read_csv(
        tsv_path,
        sep='\t',
        engine="python",
        quoting=3, # csv.QUOTE_NONE = 3
    )
    for line in df.sentence:
        print(line)
    #? Перевірка чи всі аудіо існують
    # df["exists"] = df["path"].apply(lambda p: os.path.exists(os.path.join(data_path, p)))
    # missing = df[~df["exists"]]
    #head 1000
    df = df.head(example_count)
    #print(df)
    # info
    print(f"All files: {len(df)}")
    # print(f"Exists files: {df["exists"].sum()}")
    # print(f"Missing files: {len(missing)}")
    df['sentence'] = df['sentence'].apply(clean_text)
    return df

def load_tsv_full(tsv_path: str):
    df = pd.read_csv(tsv_path, sep='\t')
    df['sentence'] = df['sentence'].apply(clean_text)
    return df


def load_symbols(df:DataFrame):
    unique_symbols = set()
    for line in df.sentence:
        for symbol in line:
            unique_symbols.add(symbol)
    alphabet = sorted(list(unique_symbols))
    char2idx = {c: i+1 for i, c in enumerate(alphabet)} #0 = blank \0
    idx2char = {i+1 : c for i, c in enumerate(alphabet)}
    num_classes =  len(alphabet)
    return alphabet, char2idx, idx2char, num_classes

#def optimal_length_df(data_path: str, example_count: int):
def optimal_length(data_path: str, example_count: int, num_features: int):
    files = glob.glob(os.path.join(data_path, "*.mp3"))
    samples = random.sample(files, min(example_count, len(files)))
    lengths = []
    for path in samples:
        y, sr = librosa.load(path, sr=16000)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=num_features).T
        lengths.append(len(mfcc))
    # print(f"Count = {len(lengths)}")
    percen = np.percentile(lengths, [50, 75, 90, 95, 99, 100])
    # print(f"Percentile = {percen}")
    return int(max(percen))

def extract_features(path: str, num_features: int, input_length: int):
    y, sr = librosa.load(path, sr=16000)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=num_features).T
    if len(mfcc) < input_length:
        mfcc = np.pad(mfcc, ((0, input_length - len(mfcc)), (0, 0)), mode='constant')
    else:
        mfcc = mfcc[:input_length, :]
    return mfcc
def encode_text(text: str, char2idx: dict):
    text = text.lower().strip()
    return [char2idx[c] for c in text if c in char2idx]

def fill_data(data_path: str, df: DataFrame, num_features: int, input_length: int, char2idx: dict):
    X, Y, input_lengths, label_lengths = [], [], [], []
    for i, row in tqdm(df.iterrows(), total=len(df)):
        file_path = os.path.join(data_path, row.path)
        # if not os.path.exists(file_path):
        #     continue
        mfcc = extract_features(file_path, num_features, input_length)
        label = encode_text(row.sentence, char2idx)
        if len(label) == 0:
            continue
        X.append(mfcc)
        Y.append(label)
        input_lengths.append(len(mfcc))
        label_lengths.append(len(label))
    # Вирівнювання
#    max_input_len = np.max(input_lengths)
    max_label_len = np.max(label_lengths)
    Y_padded = np.zeros((len(Y), max_label_len))
    for i in range(len(Y)):
        Y_padded[i, :len(Y[i])] = Y[i]
    X = np.array(X)
    input_lengths = np.array(input_lengths)
    label_lengths = np.array(label_lengths)
    return X, Y, Y_padded, input_lengths, label_lengths


###############
#path to file
###################
# Шляхи
TSV_PATH = "content/uk/validated.tsv"
DATA_PATH = "content/uk/clips"
# Змінні
EXAMPLE_COUNT = 2  # Для швидкої перевірки 300
NUM_FEATURES = 40  # 13-40
###################
#DF = load_tsv(TSV_PATH, EXAMPLE_COUNT )
DF = load_tsv(TSV_PATH, DATA_PATH, EXAMPLE_COUNT )
# alphabet, char2idx, idx2char, num_classes = load_symbols(load_tsv_full(DF))
alphabet, char2idx, idx2char, num_classes = (
    load_symbols(DF)
    #load_symbols(load_tsv_full(TSV_PATH))
)
print(alphabet)
input_length = 310
#input_length = optimal_length(DATA_PATH, DF, NUM_FEATURES)
print(input_length)
X, Y, Y_padded, input_lengths, label_lengths = (
    fill_data(DATA_PATH, DF, NUM_FEATURES, input_length, char2idx)
)

