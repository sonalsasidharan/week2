import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from collections import Counter


nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')

# 1. Example paragraph 
text = "The stock market surged today as technology companies reported strong earnings. Investors are optimistic about the economic recovery, despite inflation concerns."

# 2. Tokenize text
tokens = word_tokenize(text)

# 3. Remove stopwords
stop_words = set(stopwords.words('english'))
filtered_tokens = [word for word in tokens if word.lower() not in stop_words and word.isalpha()]

# 4. POS tagging
pos_tags = nltk.pos_tag(filtered_tokens)

# 5. Count nouns, verbs, and adjectives
pos_counts = Counter(tag for word, tag in pos_tags)

num_nouns = sum(count for tag, count in pos_counts.items() if tag.startswith('NN'))   # Nouns
num_verbs = sum(count for tag, count in pos_counts.items() if tag.startswith('VB'))   # Verbs
num_adjs  = sum(count for tag, count in pos_counts.items() if tag.startswith('JJ'))   # Adjectives

# 6. Output
print("Filtered Tokens:", filtered_tokens)
print("POS Tags:", pos_tags)
print(f"Nouns: {num_nouns}, Verbs: {num_verbs}, Adjectives: {num_adjs}")