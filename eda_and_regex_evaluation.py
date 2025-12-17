import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import ast
import json
import os
from collections import Counter
from dataclasses import dataclass
from typing import List, Dict, Optional, Any
from tqdm import tqdm

# Try to import wordcloud
try:
    from wordcloud import WordCloud
    HAS_WORDCLOUD = True
except ImportError:
    print("Warning: 'wordcloud' library not found. Word Cloud generation will be skipped.")
    print("To install: pip install wordcloud")
    HAS_WORDCLOUD = False

# Set plot style
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# ==========================================
# 1. Configuration
# ==========================================
@dataclass
class ProjectConfig:
    RECIPENLG_PATH: str = r'data/RecipeNLG/full_dataset.csv'
    TASTESET_PATH: str = r'data/TASTEset/TASTEset.csv'
    OUTPUT_DIR: str = 'eda_outputs'
    SAMPLE_SIZE: int = 50000
    RANDOM_SEED: int = 42

config = ProjectConfig()

# Ensure output directory exists
os.makedirs(config.OUTPUT_DIR, exist_ok=True)

# ==========================================
# 2. Text Processor (Regex Strategy)
# ==========================================
class TextProcessor:
    """Utility class for text processing and regex extraction."""
    
    # Regex Patterns
    REGEX_QUANTITY = re.compile(r"(\d+\s\d+/\d+|\d+/\d+|\d+\.\d+|\d+)")
    REGEX_UNIT = re.compile(
        r"\b(cup|cups|c\.|tsp|teaspoon|teaspoons|tbsp|tablespoon|tablespoons|oz|ounce|ounces|lb|pound|pounds|g|gram|grams|kg|ml|l|liter|liters|gallon|gallons|pint|pints|quart|quarts|clove|cloves|slice|slices|piece|pieces|pinch|pinches|can|cans|jar|jars|package|packages|stick|sticks|bag|bags)\b",
        re.IGNORECASE
    )

    @staticmethod
    def safe_literal_eval(val: Any) -> Any:
        if isinstance(val, list): return val
        if pd.isna(val) or val == "": return []
        try:
            return ast.literal_eval(val)
        except (ValueError, SyntaxError):
            return []

    @staticmethod
    def normalize_fraction(text: str) -> str:
        fractions = {
            "½": " 1/2", "⅓": " 1/3", "⅔": " 2/3",
            "¼": " 1/4", "¾": " 3/4", "⅛": " 1/8", "⅜": " 3/8"
        }
        for char, repl in fractions.items():
            text = text.replace(char, repl)
        return text

    @staticmethod
    def clean_string(text: str) -> str:
        if not isinstance(text, str): return ""
        text = TextProcessor.normalize_fraction(text)
        text = text.lower().strip()
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"\(optional\)", "", text)
        text = text.rstrip(" .,;-")
        return text

    @staticmethod
    def parse_ingredient_heuristic(text: str) -> Dict[str, str]:
        clean_text = TextProcessor.clean_string(text)

        # 1. Quantity
        qty_match = TextProcessor.REGEX_QUANTITY.match(clean_text)
        quantity = qty_match.group(0) if qty_match else None
        remaining = clean_text[len(quantity):].strip() if quantity else clean_text

        # 2. Unit
        unit_match = TextProcessor.REGEX_UNIT.search(remaining)
        unit = unit_match.group(0) if unit_match else None

        # 3. Name
        if unit and unit_match:
            end_unit_idx = unit_match.end()
            name = remaining[end_unit_idx:].strip()
        elif quantity:
            name = remaining
        else:
            name = clean_text

        name = re.sub(r"^of\s+", "", name).strip()
        name = name.strip(" -.,")

        return {
            "raw": clean_text,
            "quantity": quantity,
            "unit": unit,
            "name": name
        }

# ==========================================
# 3. EDA Functions
# ==========================================
def generate_wordcloud(text_data: List[str], output_path: str, title: str = "Word Cloud"):
    """Generates and saves a word cloud from a list of strings."""
    if not HAS_WORDCLOUD:
        return

    print(f"Generating Word Cloud: {title}...")
    long_string = ','.join(list(text_data))
    
    wordcloud = WordCloud(
        background_color="white", 
        max_words=5000, 
        contour_width=3, 
        contour_color='steelblue',
        width=1600,
        height=800
    ).generate(long_string)
    
    plt.figure(figsize=(20, 10))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis("off")
    plt.title(title, fontsize=20)
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"Saved to {output_path}")

def plot_entity_distribution(df: pd.DataFrame, output_path: str):
    """Plots the distribution of entity labels in TASTEset."""
    print("Plotting Entity Distribution...")
    entity_counts = Counter()
    for entities in df['entities']:
        for entity in entities:
            entity_counts[entity['type']] += 1
            
    df_entities = pd.DataFrame.from_dict(entity_counts, orient='index', columns=['Count']).reset_index()
    df_entities.rename(columns={'index': 'Label'}, inplace=True)
    df_entities = df_entities.sort_values('Count', ascending=False)

    plt.figure(figsize=(12, 6))
    sns.barplot(data=df_entities, x='Count', y='Label', hue='Label', legend=False)
    plt.title('Frequency of Entity Labels in TASTEset')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved to {output_path}")

def generate_cooccurrence_heatmap(df: pd.DataFrame, output_path: str, top_n: int = 20):
    """Generates a co-occurrence heatmap for the top N ingredients."""
    print(f"Generating Co-occurrence Heatmap for top {top_n} ingredients...")
    
    # 1. Extract cleaned names
    def get_clean_names(ing_list):
        return [TextProcessor.parse_ingredient_heuristic(i)['name'] for i in ing_list]
        
    tqdm.pandas(desc="Cleaning ingredients for Heatmap")
    clean_ingredients = df['ingredients'].progress_apply(get_clean_names)
    
    # 2. Get Top N Ingredients
    all_ings = [ing for sublist in clean_ingredients for ing in sublist if ing]
    top_ings = [ing for ing, count in Counter(all_ings).most_common(top_n)]
    
    # 3. Build Binary Matrix for Top N
    rows = []
    for ing_list in clean_ingredients:
        # Only keep ingredients in the top_n set
        relevant_ings = set(ing_list).intersection(top_ings)
        rows.append({ing: 1 for ing in relevant_ings})
        
    df_binary = pd.DataFrame(rows).fillna(0)
    
    # Sort columns by frequency to have a nicer matrix
    df_binary = df_binary[top_ings]
    
    # 4. Compute Correlation
    corr_matrix = df_binary.corr()
    
    # 5. Plot
    plt.figure(figsize=(14, 12))
    sns.heatmap(
        corr_matrix, 
        annot=True, 
        fmt=".2f", 
        cmap="coolwarm", 
        center=0,
        square=True,
        linewidths=.5,
        cbar_kws={"shrink": .5}
    )
    plt.title(f"Ingredient Co-occurrence Correlation (Top {top_n})", fontsize=16)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved to {output_path}")

# ==========================================
# 4. Evaluation Functions
# ==========================================


def analyze_recipenlg_coverage(df: pd.DataFrame):
    """Analyzes what % of RecipeNLG ingredients yield extracted structures."""
    print("Analyzing RecipeNLG Extraction Coverage...")
    
    def analyze_single(ingredient_list):
        parsed = [TextProcessor.parse_ingredient_heuristic(i) for i in ingredient_list]
        has_qty = sum(1 for p in parsed if p['quantity'])
        has_unit = sum(1 for p in parsed if p['unit'])
        return has_qty, has_unit, len(ingredient_list)

    # Use a smaller sample for speed if needed, but here we used the global sample
    tqdm.pandas(desc="Analyzing Coverage")
    results = df['ingredients'].progress_apply(analyze_single)
    
    df_cov = pd.DataFrame(results.tolist(), columns=['qty', 'unit', 'total'])
    
    total_ing = df_cov['total'].sum()
    total_qty = df_cov['qty'].sum()
    total_unit = df_cov['unit'].sum()
    
    print("-" * 30)
    print("RECIPENLG COVERAGE ANALYSIS")
    print("-" * 30)
    print(f"Total Ingredients: {total_ing}")
    print(f"With Quantity:     {total_qty} ({total_qty/total_ing:.1%})")
    print(f"With Unit:         {total_unit} ({total_unit/total_ing:.1%})")
    print("-" * 30)

# ==========================================
# 5. Main Execution
# ==========================================
def main():
    # --- 1. Load RecipeNLG ---
    print(f"Loading RecipeNLG from {config.RECIPENLG_PATH}...")
    if os.path.exists(config.RECIPENLG_PATH):
        df_recipe = pd.read_csv(config.RECIPENLG_PATH)
        # Sample
        if len(df_recipe) > config.SAMPLE_SIZE:
            df_recipe = df_recipe.sample(config.SAMPLE_SIZE, random_state=config.RANDOM_SEED)
        
        # Parse Lists
        df_recipe['ingredients'] = df_recipe['ingredients'].apply(TextProcessor.safe_literal_eval)
        
        # Flatten ingredients for Word Cloud
        all_ingredients_text = [ing for sublist in df_recipe['ingredients'] for ing in sublist]
        
        # Generate Word Cloud
        generate_wordcloud(
            all_ingredients_text, 
            os.path.join(config.OUTPUT_DIR, 'recipenlg_ingredients_wordcloud.png'),
            "Most Common Words in Recipe Ingredients"
        )
        
        # Generate Heatmap
        generate_cooccurrence_heatmap(
            df_recipe, 
            os.path.join(config.OUTPUT_DIR, 'recipenlg_ingredient_heatmap.png'),
            top_n=20
        )

        # --- Evaluated Regex on RecipeNLG (Visual) ---
        print("Generating Word Cloud from EXTRACTED Names (Regex Evaluation)...")
        # Extract names using the heuristic
        extracted_names = []
        for ing_list in df_recipe['ingredients']:
            for ing in ing_list:
                parsed = TextProcessor.parse_ingredient_heuristic(ing)
                if parsed['name']:
                    extracted_names.append(parsed['name'])
        
        generate_wordcloud(
            extracted_names, 
            os.path.join(config.OUTPUT_DIR, 'recipenlg_extracted_names_wordcloud.png'),
            "Most Common Extracted Ingredient Names (Regex Result)"
        )
        
        # Analyze Coverage
        analyze_recipenlg_coverage(df_recipe)
        
    else:
        print(f"Error: RecipeNLG file not found at {config.RECIPENLG_PATH}")

    # --- 2. Load TASTEset ---
    print(f"\nLoading TASTEset from {config.TASTESET_PATH}...")
    if os.path.exists(config.TASTESET_PATH):
        df_taste = pd.read_csv(config.TASTESET_PATH)
        df_taste['entities'] = df_taste['ingredients_entities'].apply(json.loads)
        
        # Visualize Distribution
        plot_entity_distribution(df_taste, os.path.join(config.OUTPUT_DIR, 'tasteset_distribution.png'))
        
        # Regex Evaluation Removed (User Request)
        
    else:
        print(f"Error: TASTEset file not found at {config.TASTESET_PATH}")

if __name__ == "__main__":
    main()
