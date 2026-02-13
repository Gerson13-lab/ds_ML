import itertools
import string
import csv
import math

def generate_bigrams(word):
    lower = word[:-1]
    upper = word[1:]
    bigram_gen = map(lambda l,u: l+u, lower, upper)
    for bigram in bigram_gen:
        yield bigram

def generate_trigrams(word):
    first = word[:-2]
    second = word[1:-1]
    third = word[2:]
    
    trigram_gen = map(lambda a,b,c: a+b+c, first, second, third)
    
    for trigram in trigram_gen:
        yield trigram


def compute_frequencies(data, language):
    bigram_freqs = {a+b:0 for (a,b) in itertools.product(
        string.ascii_lowercase, string.ascii_lowercase)}

    #initialize trigram dictionary
    trigram_freqs = {a+b+c:0 for (a,b,c) in itertools.product( 
        string.ascii_lowercase,
        string.ascii_lowercase,
        string.ascii_lowercase)}

    letter_freqs = {a:0 for a in string.ascii_lowercase}

    filtered = filter(lambda x: x[1] == language, data)

    for (name, _) in filtered:
        name = "".join(c for c in name if c in string.ascii_lowercase)


        for bigram in generate_bigrams(name):
            bigram_freqs[bigram] += 1

        for trigram in generate_trigrams(name):
            trigram_freqs[trigram] += 1

    return bigram_freqs, trigram_freqs, letter_freqs


data = []

with open("Russian-and-English-dev.txt", "r") as f:
    for line in f:
        colms = line.strip().split(",")
        name = colms[0]
        language = colms[1]
        data.append((name.lower(), language))

bigram_freqs, trigram_freqs, letter_freqs = compute_frequencies(data, "English")



sorted_bigrams = sorted(
    bigram_freqs.items(),
    key=lambda x: x[1],
    reverse=True
)

#for bg, count in sorted_bigrams[:10]:
    #print(bg, count)

sorted_bigrams = sorted(
    bigram_freqs.items(),
    key=lambda x: x[1],
    reverse=True
)

#for bg, count in sorted_bigrams[:10]:
    #print(bg, count)

least = sorted(
    bigram_freqs.items(),
    key=lambda x: x[1]
)
#print()
#for bg, count in least[:10]:
    #print(bg, count)

sorted_trigrams = sorted(
    trigram_freqs.items(),
    key=lambda x: x[1],
    reverse=True
)

print("\nTop 10 trigrams:")
for tg, count in sorted_trigrams[:10]:
    print(tg, count)

least_trigrams = sorted(
    trigram_freqs.items(),
    key = lambda x: x[1]
)

print()
print("\nLeast frequent trigrams")
for tg, count in least_trigrams[:10]:
    print(tg, count)


#code below answers question 3

eng_bigrams, _, _ = compute_frequencies(data, "English")
rus_bigrams, _, _ = compute_frequencies(data, "Russian")

eng_total = sum(eng_bigrams.values())
rus_total = sum(rus_bigrams.values())



def score_name(name, bigram_freqs, total):
    name = "".join(c for c in name if c in string.ascii_lowercase)

    score = 0

    for bg in generate_bigrams(name):
        prob = (bigram_freqs[bg] + 1) / (total + 676) #laplace smoothing to solve when bigram is 0.
        score += math.log(prob)

    return score

def predict(name):
    eng_score = score_name(name, eng_bigrams, eng_total)
    rus_score = score_name(name, rus_bigrams, rus_total)

    if rus_score > eng_score:
        return "Russian"
    else:
        return "English"



tp = 0
fp = 0
fn = 0

for (name, true_lang) in data:
    pred = predict(name)

    if pred == "Russian" and true_lang == "Russian":
        tp += 1
    elif pred == "Russian" and true_lang == "English":
        fp += 1
    elif pred == "English" and true_lang == "Russian":
        fn += 1

precision = tp / (tp + fp)
recall = tp / (tp + fn)

print("\nPrecision:", precision)
print("Recall:", recall)

