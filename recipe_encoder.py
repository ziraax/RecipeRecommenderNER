# ==============================================================================
# PHASE 4 : INFÉRENCE & GÉNÉRATION D'EMBEDDINGS (Semantic Pooling)
# ==============================================================================
# WARN: Ce code met environ une vingtaine de minutes à run sur CPU, il est préférable de lancer sur GPU/Colab si possible. 

import torch
from tqdm.auto import tqdm
import pandas as pd
import numpy as np


# MOTEUR D'ENCODAGE SÉMANTIQUE 
class RecipeEncoder:
    def __init__(self, model, tokenizer, device=None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        self.model.eval() # Mode évaluation (désactive dropout)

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

                label = ner_engine.id2label[label_idx.item()]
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

# --- 3. APPLICATION SUR RECIPENLG (Batch Processing) ---
encoder = RecipeEncoder(ner_engine.model, ner_engine.tokenizer)

# On prépare le DataFrame final
df_final = pipeline.df_recipe.copy()
all_vectors = []
all_extracted_entities = []

print("Démarrage de l'inférence sur RecipeNLG...")

# On traite ingrédient par ingrédient ou recette par recette ?
# Pour simplifier et aller vite : on concatène les ingrédients d'une recette en une seule phrase.
# Ex: ["2 eggs", "1 cup flour"] -> "2 eggs. 1 cup flour."
# C'est une approximation acceptable pour avoir un vecteur global de recette.

raw_texts = df_final['ingredients'].apply(lambda x: ". ".join(x) if isinstance(x, list) else "")

BATCH_SIZE = 64
total = len(raw_texts)

for i in tqdm(range(0, total, BATCH_SIZE), desc="Vectorisation"):
    batch_texts = raw_texts.iloc[i:i+BATCH_SIZE].tolist()

    # Inférence
    vectors, entities = encoder.predict_and_embed(batch_texts)

    all_vectors.extend(vectors)
    all_extracted_entities.extend(entities)

# Ajout au DataFrame
df_final['recipe_vector'] = all_vectors
df_final['ai_tags'] = all_extracted_entities

print("Inférence terminée.")
print(f"Dimension des vecteurs : {len(all_vectors[0])} (doit être 2304)")