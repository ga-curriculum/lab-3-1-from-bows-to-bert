# Lab 3.1: From Bag-of-Words to BERT

## Introduction

Welcome to Unit 3: NLP & LLMs! In this lab, you'll explore the evolution of text representation in Natural Language Processing, from simple word counting to sophisticated contextual embeddings. You'll implement all four major representation methods—CountVectorizer, TF-IDF, Word2Vec, and BERT—on the same sentiment analysis task, comparing their performance, speed, and use cases.

---

## Learning Objectives

By the end of this lab, you'll be able to:

- Understand why converting text to numbers is the foundation of all NLP
- Implement sparse representations (CountVectorizer, TF-IDF) with scikit-learn
- Use pre-trained Word2Vec embeddings via spaCy
- Apply BERT contextual embeddings with sentence-transformers
- Compare all four methods on accuracy, speed, and vector characteristics
- Make informed decisions about which method to use based on real-world constraints
- Recognize the power of pre-training in modern NLP
- Understand trade-offs between speed, accuracy, interpretability, and cost

---

## Getting Started

### Prerequisites

Before beginning this lab, ensure you have:
- Completed Unit 2 (Deep Learning fundamentals)
- Understanding of classification tasks and model evaluation
- Familiarity with Python, pandas, scikit-learn
- Python 3.9 or higher installed
- Stable internet connection (for downloading pre-trained models)

### Setup Instructions

**Option 1: Local Setup**

1. Navigate to the lab directory: `cd lab3_1_bow_to_bert`
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```
4. Download spaCy model (includes Word2Vec vectors):
   ```bash
   python -m spacy download en_core_web_md
   ```
5. Launch Jupyter:
   ```bash
   jupyter notebook lab3_1_bow_to_bert.ipynb
   ```

**Option 2: Google Colab**

1. Upload the notebook to Google Drive
2. Open with Google Colab
3. Run setup cell to install all dependencies
4. Models will auto-download when first used

### Lab Structure

Files included:
- `README.md` - This file with lab instructions
- `lab3_1_bow_to_bert.ipynb` - Main notebook with exercises
- `requirements.txt` - Python dependencies
- `instructor_guide.md` - 120-minute theory session

---

## Exercise Overview

You'll implement four text representation methods on a sentiment analysis task using the **IMDB movie reviews dataset** (25,000 train, 25,000 test). The progression goes from simple → sophisticated, sparse → dense, and static → contextual. You'll see how pre-training revolutionizes NLP, with clear performance differences on real-world data.

### The Task: Sentiment Analysis on IMDB Reviews

**Input:** Movie review text  
**Output:** Positive (1) or Negative (0)

**Dataset:** IMDB movie reviews (via Hugging Face datasets)
- 25,000 training reviews (balanced: 12,500 positive, 12,500 negative)
- 25,000 test reviews (balanced)
- Real movie reviews with natural language complexity

**Example:**
- "This movie is fantastic! Best film I've seen all year." → 1 (Positive)
- "Absolutely terrible. Complete waste of time." → 0 (Negative)

### The Four Methods

```
Evolution of Text Representation:

1990s-2000s: Sparse Vectors (Counting)
    ├─ CountVectorizer (Bag-of-Words)
    └─ TF-IDF (Weighted Importance)

2010s: Dense Embeddings (Meaning)
    └─ Word2Vec (Static Vectors)

2018+: Contextual Embeddings (Understanding)
    └─ BERT (Dynamic Context)
```

---

## Key Concepts

### 1. Sparse Representations

**CountVectorizer (Bag-of-Words):**
- Counts word occurrences in each document
- Creates vocabulary from all unique words
- Vector dimension = vocabulary size (often 10,000+)
- Most values are zero (hence "sparse")

**Example:**
```
Doc 1: "The cat sat on the mat"
Doc 2: "The dog sat on the log"

Vocabulary: [the, cat, sat, on, mat, dog, log]
Vector 1:   [2,   1,   1,   1,  1,   0,   0]
Vector 2:   [2,   0,   1,   1,  0,   1,   1]
```

**TF-IDF (Term Frequency - Inverse Document Frequency):**
- Weights words by importance
- TF = How often in THIS document
- IDF = How rare across ALL documents
- Formula: TF-IDF = TF × log(Total docs / Docs with term)

**Effect:**
- Common words ("the", "is") get low scores
- Rare, meaningful words ("kubernetes") get high scores

**Pros:**
- ✅ Extremely fast (milliseconds)
- ✅ Interpretable (see which words matter)
- ✅ Works well for keyword matching

**Cons:**
- ❌ Loses word order ("not good" vs "good")
- ❌ No semantic understanding (synonyms different)
- ❌ High dimensionality (memory intensive)

### 2. Word2Vec (Static Embeddings)

**What it is:**
- Pre-trained dense vectors (typically 300 dimensions)
- Learned from billions of words of text
- "Words in similar contexts have similar vectors"

**Key property: Vector arithmetic**
```
king - man + woman ≈ queen
Paris - France + Italy ≈ Rome
```

**Limitation: Polysemy**
- One vector per word regardless of meaning
- "bank" (financial) = "bank" (river) → same vector
- Cannot distinguish different meanings

**For documents:**
- Average all word vectors in document
- Simple but loses information

**Pros:**
- ✅ Captures semantic similarity
- ✅ Smaller dimensions (300 vs 10,000+)
- ✅ Fast inference

**Cons:**
- ❌ Averaging loses context
- ❌ Polysemy problem
- ❌ Still limited understanding

### 3. BERT (Contextual Embeddings)

**What it is:**
- Transformer-based language model
- Pre-trained on billions of sentences
- Generates different vectors for same word in different contexts

**Key innovation: Context matters**
```
"I deposited money at the bank"     → financial vector
"I sat by the river bank"           → geographic vector
```

**Pre-training power:**
- Already knows language before seeing your data
- Understands sentiment, syntax, semantics
- Few training examples needed

**Pros:**
- ✅ Solves polysemy (context-aware)
- ✅ State-of-the-art accuracy
- ✅ Strong with small datasets
- ✅ Transfer learning ready

**Cons:**
- ❌ Slower inference (GPU recommended)
- ❌ Larger models (~80MB+ download)
- ❌ Less interpretable
- ❌ Higher computational cost

---

## What to Expect

### Expected Results (5,000 training samples)

| Method | Accuracy | Speed | Vector Size | Pre-trained |
|--------|----------|-------|-------------|-------------|
| CountVectorizer | ~85% | ⚡ ~2s | 5,000 dims | ❌ |
| TF-IDF | ~87% | ⚡ ~2s | 5,000 dims | ❌ |
| Word2Vec | ~83% | 🏃 ~60s | 300 dims | ✅ |
| BERT | 🎯 ~90% | 🐢 ~120s | 384 dims | ✅ |

**Why this pattern?**
- Sparse methods (CountVectorizer, TF-IDF): Fast, decent baseline (~85-87%)
- Word2Vec: Averaging loses context, underperforms despite pre-training
- BERT: Contextual embeddings capture nuance, best accuracy (~88-92%)

**With full 25K samples:**
- CountVectorizer: ~87-88%
- TF-IDF: ~88-89%
- Word2Vec: ~84-86%
- BERT: ~91-93%

**Key insight:** Real dataset shows meaningful performance differences between methods!

### Training Configuration

- **Dataset:** IMDB movie reviews (25,000 train, 25,000 test)
- **Subset for speed:** Adjustable (2,000-25,000 samples)
- **Recommended:** 5,000 train, 1,000 test for good balance
- **Task:** Binary classification (positive/negative)
- **Classifier:** Logistic Regression (simple, fast baseline)
- **Evaluation:** Accuracy, classification report, confusion matrix

---

## Common Issues and Troubleshooting

### Issue: "Module 'spacy' has no attribute 'load'"

**Cause:** spaCy model not downloaded  
**Solution:**
```bash
python -m spacy download en_core_web_md
```

### Issue: "No module named 'sentence_transformers'"

**Cause:** Package not installed  
**Solution:**
```bash
pip install sentence-transformers
```

### Issue: BERT model download fails

**Cause:** Network issues or cache problems  
**Solution:**
```bash
# Clear cache
rm -rf ~/.cache/huggingface/
# Retry in notebook
```

### Issue: "Module 'datasets' has no attribute 'load_dataset'"

**Cause:** datasets library not installed  
**Solution:**
```bash
pip install datasets
```

### Issue: "Why is accuracy only 85%?"

**Cause:** Expected! Real-world data is harder  
**Reality:** 85-90% is good performance on IMDB  
**Improvement:** Try with more training data (10K-25K samples)

### Issue: BERT model download fails

**Cause:** Network issues or cache problems  
**Solution:**
```bash
# Clear cache
rm -rf ~/.cache/huggingface/
# Retry in notebook
```

### Issue: Out of memory during BERT encoding

**Cause:** Processing too many samples at once  
**Solution:**
- Reduce batch size: `sbert.encode(texts, batch_size=16)`
- Reduce dataset size: Use 2,000 samples instead of 5,000
- Use GPU if available (much more memory)

---

## Lab Workflow

```
1. Setup
   - Import libraries
   - Load sample dataset (6 reviews)
   ↓
2. Part 1: Sparse Methods
   - Implement CountVectorizer
   - Implement TF-IDF
   - Train Logistic Regression
   - Evaluate accuracy
   ↓
3. Part 2: Word2Vec
   - Load spaCy model (en_core_web_md)
   - Convert documents to vectors (averaging)
   - Train classifier
   - Evaluate accuracy
   ↓
4. Part 3: BERT
   - Load sentence-transformers model
   - Encode documents (contextual)
   - Train classifier
   - Evaluate accuracy
   ↓
5. Comparison
   - Compare all four methods
   - Analyze accuracy, speed, vector shapes
   - Discuss trade-offs
   ↓
6. Real-World Considerations
   - When to use which method?
   - Speed vs accuracy
   - Cost vs performance
```

---

## Key Insights to Discover

### 1. Pre-training Provides Strong Baseline

BERT achieves ~90% accuracy because:
- Pre-trained on billions of sentences
- Already knows "fantastic" = positive, "terrible" = negative
- Contextual understanding captures nuance and negation

### 2. Sparse Methods Are Viable Baselines

CountVectorizer and TF-IDF achieve ~85-87% because:
- Real dataset has enough samples (5,000+) to learn patterns
- Simple methods work well when data is sufficient
- Fast inference makes them production-ready

### 3. Averaging Loses Information

Word2Vec underperforms (~83%) despite pre-training because:
- Averaging word vectors is crude: "not good" → neutral-ish
- Lost negation, lost word order, lost emphasis
- Static embeddings miss sentence-level meaning

### 4. Context Matters

BERT understands "not good" is negative because:
- Reads entire sentence, not just averaging
- Attention mechanism captures relationships
- Contextual representation preserves meaning
- ~3-5% accuracy gain over TF-IDF justifies cost in many applications

---

## Real-World Decision Framework

### Use TF-IDF when:
- ✅ Speed is critical (real-time, high throughput)
- ✅ Interpretability required (legal, medical)
- ✅ Simple task (keyword matching, document search)
- ✅ Limited budget (CPU-only infrastructure)

**Examples:** Log analysis, document deduplication, simple search

### Use Word2Vec when:
- ✅ Need semantic understanding but not context
- ✅ Middle ground between TF-IDF and BERT
- ✅ Document clustering, basic similarity

**Note:** Less common now as BERT has gotten faster

### Use BERT when:
- ✅ Accuracy is paramount
- ✅ True language understanding needed
- ✅ Budget allows GPU inference
- ✅ Latency acceptable (<500ms)

**Examples:** Chatbots, content moderation, sentiment analysis, question answering

---

## Experiments to Try

After completing the basic lab:

### 1. Vary Dataset Size
- Start with 2,000 samples (fast testing)
- Try 5,000 samples (good balance)
- Use 10,000 samples (better performance)
- Full 25,000 samples (best results, slower)
- Plot accuracy vs dataset size

### 2. Try Different Classifiers
- Random Forest instead of Logistic Regression
- SVM with different kernels (linear, RBF)
- XGBoost for gradient boosting
- Compare classifier impact on each representation

### 3. Different BERT Models
- 'all-mpnet-base-v2' (larger, better, slower)
- 'distilbert-base-nli-mean-tokens' (faster, smaller)
- 'paraphrase-MiniLM-L6-v2' (specialized for similarity)
- Compare accuracy vs speed trade-offs

### 4. Hybrid Approach
- Use TF-IDF to filter/rank top 1000 reviews
- Use BERT for final classification on filtered set
- Best of both worlds: speed + accuracy

### 5. Fine-tuning BERT
- Use `transformers` library for full fine-tuning
- Compare fine-tuned vs pre-trained only
- Observe accuracy improvement (typically 2-3%)

### 6. Error Analysis
- Which reviews does BERT get right that TF-IDF misses?
- Are there patterns (length, complexity, negation)?
- Can you improve TF-IDF based on insights?

---

## Tips for Success

- **Start with sparse methods** - They're simple and fast
- **Expect low accuracy** - 6 samples is intentionally tiny
- **Let models download** - First BERT run takes 1-2 minutes
- **Print vector shapes** - Understand dimensionality differences
- **Read error messages** - Installation issues are common, solvable
- **Compare systematically** - Same data, same classifier, only representation changes
- **Think about trade-offs** - No universal "best" method
- **Connect to theory** - Understand WHY each method behaves as it does

---

## Comparison with Unit 2

| Aspect | Unit 2 (Images) | Unit 3 (Text) |
|--------|-----------------|---------------|
| Data type | Spatial (2D) | Sequential (1D) |
| Input | Pixels | Words |
| Challenge | Spatial structure | Meaning & context |
| Simple method | Fully-connected NN | Bag-of-Words |
| Advanced method | CNNs | BERT/Transformers |
| Key innovation | Convolution | Attention |

---

## Additional Resources

### Essential:
- [Sentence-Transformers Docs](https://www.sbert.net/) - BERT implementation
- [spaCy Vectors Tutorial](https://spacy.io/usage/vectors-similarity)
- [scikit-learn Text Features](https://scikit-learn.org/stable/modules/feature_extraction.html)

### Deep Dives:
- [The Illustrated Word2Vec](https://jalammar.github.io/illustrated-word2vec/)
- [The Illustrated BERT](https://jalammar.github.io/illustrated-bert/)
- [BERT Paper (Devlin et al.)](https://arxiv.org/abs/1810.04805)

### Videos:
- [Word Embeddings - Stanford CS224N](https://www.youtube.com/watch?v=8rXD5-xhemo)
- [BERT Explained - CodeEmporium](https://www.youtube.com/watch?v=xI0HHN5XKDo)

---

Good luck exploring the evolution of NLP! Remember: understanding these fundamentals prepares you for working with modern LLMs in later labs. 🚀
