import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter
import math
import ast
import os
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# ==========================================
# 1. SETUP & UTILS
# ==========================================

print("=== INITIALIZING ASSESSMENT PIPELINE ===")

MODEL_PATH = "saved_ner_model"
DATA_PATH = "recipe_smart_data.parquet"

# Check if model exists
if not os.path.exists(MODEL_PATH):
    print(f"ERROR: Model directory '{MODEL_PATH}' not found.")
    exit(1)

# Check if data exists
if not os.path.exists(DATA_PATH):
    print(f"ERROR: Data file '{DATA_PATH}' not found.")
    exit(1)

# Load Model
print(f"Loading NER Model from {MODEL_PATH}...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForTokenClassification.from_pretrained(MODEL_PATH)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    print("Model loaded successfully.")
except Exception as e:
    print(f"CRITICAL ERROR loading model: {e}")
    exit(1)

# Load Data
print(f"Loading Data from {DATA_PATH}...")
df_final = pd.read_parquet(DATA_PATH)
# Ensure vectors are numpy arrays (parquet sometimes loads as lists)
if 'recipe_vector' in df_final.columns and isinstance(df_final['recipe_vector'].iloc[0], (list, np.ndarray)):
    # If it's a list, converting to np.array is good practice if not already
    # But read_parquet with pyarrow usually handles it. We'll ensure consistency inside classes if needed.
    pass
else:
    print("WARNING: 'recipe_vector' column implies extraction might be missing.")

print(f"Data Loaded. Shape: {df_final.shape}")

# ==========================================
# 2. RECIPE ENCODER
# ==========================================

class RecipeEncoder:
    def __init__(self, model, tokenizer, device=None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        self.model.eval() # Mode évaluation (désactive dropout)
        # Access id2label from model config
        self.id2label = model.config.id2label

    def predict_and_embed(self, text_list):
        """
        Passe une liste d'ingrédients bruts et retourne :
        1. Les entités détectées (pour affichage/vérification)
        2. Le vecteur sémantique structuré (pour le moteur de recommandation)
        """
        # Tokenisation
        inputs = self.tokenizer(
            text_list,
            is_split_into_words=False, # Ici on passe des phrases complètes
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)

        # Récupération des Logits (Prédictions) et Hidden States (Vecteurs)
        logits = outputs.logits # (Batch, Seq, Labels)
        hidden_states = outputs.hidden_states[-1] # Dernière couche (Batch, Seq, 768)

        predictions = torch.argmax(logits, dim=2)

        batch_embeddings = []
        batch_entities = []

        # Boucle sur chaque phrase du batch
        for i, (pred_seq, hidden_seq, input_ids) in enumerate(zip(predictions, hidden_states, inputs.input_ids)):

            # Containers pour le pooling
            vecs_food, vecs_unit, vecs_qty = [], [], []
            tokens_found = []

            tokens = self.tokenizer.convert_ids_to_tokens(input_ids)

            for j, (token_id, label_idx) in enumerate(zip(input_ids, pred_seq)):
                # Ignorer les tokens spéciaux ([CLS], [SEP], [PAD])
                if token_id in [101, 102, 0]: continue

                # USE SELF.ID2LABEL
                label = self.id2label[label_idx.item()]
                vector = hidden_seq[j] # Vecteur de taille 768

                # Stockage pour vérification visuelle
                if label != "O":
                    tokens_found.append(f"{tokens[j]}({label})")

                # Semantic Pooling : On trie les vecteurs par type
                if "FOOD" in label:
                    vecs_food.append(vector)
                elif "UNIT" in label:
                    vecs_unit.append(vector)
                elif "QUANTITY" in label:
                    vecs_qty.append(vector)

            # Moyenne des vecteurs (Mean Pooling)
            # Si une catégorie est vide, on met un vecteur de zéros
            def mean_pool(vec_list):
                if not vec_list: return torch.zeros(768).to(self.device)
                return torch.mean(torch.stack(vec_list), dim=0)

            final_vector = torch.cat([
                mean_pool(vecs_qty),
                mean_pool(vecs_unit),
                mean_pool(vecs_food)
            ]) # Taille 768*3 = 2304

            batch_embeddings.append(final_vector.cpu().numpy())
            batch_entities.append(tokens_found)

        return batch_embeddings, batch_entities

# Instantiate Encoder
encoder = RecipeEncoder(model, tokenizer, device=device)

# ==========================================
# 3. RECOMMENDER SYSTEMS
# ==========================================

# --- SYSTEM 1: BASELINE (Vector Only) ---
class RecipeRecommender:
    def __init__(self, df, encoder):
        self.df = df.reset_index(drop=True)
        self.encoder = encoder
        print("[Baseline] Indexing vectors...")
        self.vector_matrix = np.stack(self.df['recipe_vector'].values)

    def search(self, user_query, top_k=5):
        query_vecs, query_ents = self.encoder.predict_and_embed([user_query])
        query_vector = query_vecs[0].reshape(1, -1)
        # print(f"    [AI] Detected: {query_ents[0]}")
        similarities = cosine_similarity(query_vector, self.vector_matrix).flatten()
        top_indices = similarities.argsort()[-top_k:][::-1]

        results = []
        for idx in top_indices:
            rec = self.df.iloc[idx]
            results.append({
                "score": similarities[idx],
                "title": rec['title'],
                "ingredients": rec['ingredients'],
                "ai_tags": rec['ai_tags']
            })
        return results, query_ents[0]

# --- SYSTEM 2: HYBRID (Vector + Simple Keyword Filter) ---
class HybridRecommender:
    def __init__(self, df, encoder):
        self.df = df.reset_index(drop=True)
        self.encoder = encoder
        print("[Hybrid] Indexing vectors and tokens...")
        self.vector_matrix = np.stack(self.df['recipe_vector'].values)
        self.df['token_set'] = self.df['ingredients'].apply(
            lambda x: set(" ".join(x).lower().split())
        )

    def search(self, user_query, top_k=5):
        query_vecs, query_ents_raw = self.encoder.predict_and_embed([user_query])
        query_vector = query_vecs[0].reshape(1, -1)

        query_keywords = set()
        detected_info = query_ents_raw[0]
        for item in detected_info:
            if "FOOD" in item:
                word = item.split("(")[0].replace("#", "")
                query_keywords.add(word.lower())

        semantic_scores = cosine_similarity(query_vector, self.vector_matrix).flatten()
        lexical_scores = []
        if not query_keywords:
            lexical_scores = np.zeros(len(self.df))
        else:
            for recipe_tokens in self.df['token_set']:
                overlap = len(query_keywords.intersection(recipe_tokens))
                lexical_scores.append(overlap / len(query_keywords))
            lexical_scores = np.array(lexical_scores)

        final_scores = (semantic_scores * 0.6) + (lexical_scores * 0.4)
        top_indices = final_scores.argsort()[-top_k:][::-1]

        results = []
        for idx in top_indices:
            results.append({
                "score": final_scores[idx],
                "sem_score": semantic_scores[idx],
                "lex_score": lexical_scores[idx],
                "title": self.df.iloc[idx]['title'],
                "ingredients": self.df.iloc[idx]['ingredients']
            })
        return results, detected_info

# --- SYSTEM 3: SMART (Vector + IDF Weighted Keywords) ---
class SmartRecommender:
    def __init__(self, df, encoder):
        self.df = df.reset_index(drop=True)
        self.encoder = encoder
        
        print("[Smart] Indexing vectors...")
        self.vector_matrix = np.stack(self.df['recipe_vector'].values)
        
        print("[Smart] Calculating IDF scores...")
        all_tokens = [word for sublist in self.df['ingredients'] 
                      for word in " ".join(sublist).lower().split()]
        
        token_counts = Counter(all_tokens)
        n_docs = len(self.df)
        
        self.idf_scores = {}
        for word, count in token_counts.items():
            self.idf_scores[word] = math.log(n_docs / (count + 1))
            
        self.df['token_set'] = self.df['ingredients'].apply(
            lambda x: set(" ".join(x).lower().split())
        )

    def search(self, user_query, top_k=5, alpha=0.5):
        query_vecs, query_ents_raw = self.encoder.predict_and_embed([user_query])
        query_vector = query_vecs[0].reshape(1, -1)
        
        query_keywords = set()
        current_word = ""
        detected_info = query_ents_raw[0]
        
        for i, item in enumerate(detected_info):
            token_tag = item.split("(")
            token = token_tag[0]
            tag = token_tag[1][:-1] if len(token_tag) > 1 else "O"
            
            if "FOOD" in tag:
                if token.startswith("##"):
                    current_word += token.replace("##", "")
                else:
                    if current_word:
                        query_keywords.add(current_word.lower())
                    current_word = token
            else:
                if current_word:
                    query_keywords.add(current_word.lower())
                    current_word = ""
        if current_word:
            query_keywords.add(current_word.lower())

        if not query_keywords:
            for w in user_query.lower().split():
                if w not in ["i", "want", "a", "with", "and", "the"]:
                    query_keywords.add(w)

        semantic_scores = cosine_similarity(query_vector, self.vector_matrix).flatten()
        lexical_scores = []
        max_possible_score = sum(self.idf_scores.get(w, 0) for w in query_keywords)
        if max_possible_score == 0: max_possible_score = 1 

        for doc_tokens in self.df['token_set']:
            matches = query_keywords.intersection(doc_tokens)
            score = sum(self.idf_scores.get(w, 0) for w in matches)
            lexical_scores.append(score / max_possible_score)
            
        lexical_scores = np.array(lexical_scores)
        final_scores = (semantic_scores * alpha) + (lexical_scores * (1 - alpha))
        
        top_indices = final_scores.argsort()[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            results.append({
                "score": final_scores[idx],
                "sem": semantic_scores[idx],
                "lex": lexical_scores[idx],
                "title": self.df.iloc[idx]['title'],
                "ingredients": self.df.iloc[idx]['ingredients']
            })
            
        return results, detected_info

# ==========================================
# 4. QUALITATIVE ASSESSMENT
# ==========================================

print("\n=== INSTANTIATING RECOMMENDERS ===")
rec_baseline = RecipeRecommender(df_final, encoder)
rec_hybrid = HybridRecommender(df_final, encoder)
rec_smart = SmartRecommender(df_final, encoder)

TEST_QUERIES = [
    "I have some leftover chicken breast and heavy cream, maybe a pasta dish?",
    "Looking for a vegan dessert with chocolate and strawberries",
    "Something spicy and warm for a cold winter night using beef",
    "Quick healthy salad with avocado and cherry tomatoes",
    "I have eggs, milk and flour, what can I bake?"
]

print("\n" + "="*60)
print("STARTING QUALITATIVE ASSESSMENT")
print("="*60)

for query in TEST_QUERIES:
    print(f"\nQUERY: '{query}'")
    print("-" * 60)
    
    # 1. Baseline
    results_base, ai_tags_base = rec_baseline.search(query, top_k=3)
    print(f"BASELINE (Vector only) [Detected: {ai_tags_base}]")
    for i, res in enumerate(results_base):
        ings = ", ".join(res['ingredients'][:4]) + "..."
        print(f"   {i+1}. {res['title']} (Score: {res['score']:.3f}) -> Ings: {ings}")

    # 2. Hybrid
    print("-" * 30)
    results_hyb, ai_tags_hyb = rec_hybrid.search(query, top_k=3)
    print(f"HYBRID (Vector + Keywords) [Detected: {ai_tags_hyb}]")
    for i, res in enumerate(results_hyb):
        ings = ", ".join(res['ingredients'][:4]) + "..."
        print(f"   {i+1}. {res['title']} (Score: {res['score']:.3f} | Sem: {res['sem_score']:.2f}, Lex: {res['lex_score']:.2f}) -> Ings: {ings}")

    # 3. Smart
    print("-" * 30)
    results_smart, ai_tags_smart = rec_smart.search(query, top_k=3, alpha=0.5)
    print(f"SMART (weighted IDF) [Detected: {ai_tags_smart}]")
    for i, res in enumerate(results_smart):
        ings = ", ".join(res['ingredients'][:4]) + "..."
        print(f"   {i+1}. {res['title']} (Score: {res['score']:.3f} | Sem: {res['sem']:.2f}, Lex: {res['lex']:.2f}) -> Ings: {ings}")
    
    print("="*60)

print("Assessment Complete.")
