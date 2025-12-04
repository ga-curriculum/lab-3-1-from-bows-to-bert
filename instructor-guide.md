# **Module Name: Foundations of Modern NLP - From Bag-of-Words to BERT**

**Module Time:** 120 minutes

---

**What This Module is About:**  
This module traces the evolution of text representation in NLP, from simple word counting (CountVectorizer, TF-IDF) to sophisticated contextual embeddings (Word2Vec, BERT). Students learn why different representations exist, when to use each, and gain hands-on experience comparing all four methods on the same sentiment analysis task.

**Core Objectives:**  
- Define common NLP use cases (sentiment analysis, NER, topic modeling, translation, QA)
- Contrast sparse representations (CountVectorizer, TF-IDF) with dense embeddings (Word2Vec, BERT)
- Implement all four text representation methods in scikit-learn, spaCy, and sentence-transformers
- Understand the trade-offs: speed vs accuracy, interpretability vs performance
- Recognize when to use which method based on real-world constraints

**Must-Hit Topics:**  
- NLP use cases and why text needs numerical representation
- Bag-of-Words (CountVectorizer) - simple counting, loses order
- TF-IDF - weighted importance, downweights common words
- Word2Vec - static embeddings, semantic similarity, vector arithmetic
- BERT - contextual embeddings, solves polysemy, pre-training power
- Comparative analysis: accuracy, speed, vector shapes, real-world trade-offs

---

## 1. **What Can We Do With Text? (Common NLP Use Cases)**
**(Time: ~15 minutes)**

-   **Purpose:** Establish why NLP matters and what problems it solves, motivating the need for numerical text representation.

-   **Talking Points:**
    -   **What is NLP?** Natural Language Processing enables computers to understand, interpret, and generate human language
        -   Specialized field of AI/ML focused on text and speech
        -   Bridges human communication with machine computation
        -   Powers many daily technologies (search engines, translation, voice assistants)
    
    -   **The Central Challenge:** Computers only understand numbers, but humans communicate in words
        -   Machine learning models need numerical inputs (vectors, matrices)
        -   Text is inherently symbolic and unstructured
        -   **First step of ANY NLP task:** Convert words → numbers
    
    -   **Common NLP Use Cases:**
        1. **Sentiment Analysis:** Is this review positive or negative? (Classification)
            -   Example: Amazon product reviews, social media monitoring
            -   Binary (positive/negative) or multi-class (1-5 stars)
        
        2. **Named Entity Recognition (NER):** Extract people, places, organizations from text
            -   Example: "Apple announced iPhone in Cupertino" → (Apple: ORG, iPhone: PRODUCT, Cupertino: LOC)
            -   Used in news analysis, legal document processing
        
        3. **Topic Modeling:** What are the main themes in 50,000 support tickets?
            -   Unsupervised clustering of documents
            -   Helps organizations understand customer pain points
        
        4. **Machine Translation:** English → Spanish, Chinese → English
            -   Seq2Seq (sequence-to-sequence) models
            -   Google Translate, DeepL
        
        5. **Question Answering:** "Who is the CEO?" from 10-page document
            -   Extractive (find answer in text) vs Generative (create answer)
            -   Powers chatbots, virtual assistants
    
    -   **The Common Thread:** All these tasks require converting text to numbers
        -   Quality of numerical representation directly impacts model performance
        -   This lab focuses on that critical first step

-   **Teaching Tips:**
    -   **Show examples:** Pull up Amazon reviews, demonstrate what sentiment analysis would do
    -   **Ask students:** "What NLP apps do you use daily?" (Google, Siri, Gmail autocomplete)
    -   **Emphasize scale:** "We have more text data than any other type—emails, documents, social media, etc."
    -   **Connect to previous units:** "Unit 2 was images → CNNs. Unit 3 is text → [various architectures]"
    -   **Preview journey:** "Today: representation methods. Next labs: RNNs, Transformers, LLMs"

---

## 2. **The Evolution of Text Representation**
**(Time: ~20 minutes)**

-   **Purpose:** Provide historical context and conceptual understanding of the progression from sparse to dense representations.

-   **Talking Points:**
    -   **The Timeline:**
        -   1950s-1990s: Rule-based systems (hand-crafted patterns)
        -   1990s-2000s: Statistical methods (Bag-of-Words, TF-IDF)
        -   2010s: Neural embeddings (Word2Vec 2013, GloVe 2014)
        -   2018+: Contextual embeddings (BERT 2018, GPT 2018)
    
    -   **Phase 1: Sparse Vectors (Counting Words)**
        -   **Core idea:** Represent each document as a giant vector where each dimension = one word
        -   Vocabulary size might be 50,000+ words
        -   Most values are zero (hence "sparse")
        
        -   **CountVectorizer (Bag-of-Words):**
            -   Simplest method: count how many times each word appears
            -   Example: "The cat sat on the mat" → [the:2, cat:1, sat:1, on:1, mat:1]
            -   Ignores order completely: "Dog bites man" = "Man bites dog"
            -   Vocabulary becomes feature dimensions
        
        -   **TF-IDF (Term Frequency - Inverse Document Frequency):**
            -   Improvement: weight words by importance
            -   TF = How often word appears in THIS document (local importance)
            -   IDF = How rare is word across ALL documents (global importance)
            -   Formula: TF-IDF = TF × log(Total docs / Docs containing word)
            -   **Effect:** Downweights common words ("the", "is"), boosts rare important words ("kubernetes", "mitochondria")
            -   Still sparse, still loses order, but smarter weighting
        
        -   **Pros of Sparse Methods:**
            -   ✅ Extremely fast (milliseconds)
            -   ✅ Simple to understand and debug
            -   ✅ Works well for keyword search, document similarity
            -   ✅ Interpretable (can see which words matter)
        
        -   **Cons of Sparse Methods:**
            -   ❌ Loses word order ("not good" vs "good")
            -   ❌ No semantic understanding (synonyms treated as different)
            -   ❌ Vocabulary explosion (100K+ dimensions common)
            -   ❌ Can't handle unseen words (out-of-vocabulary problem)
    
    -   **Phase 2: Dense Embeddings (Understanding Meaning)**
        -   **Core idea:** Represent words as dense vectors (e.g., 300 dimensions) where every value matters
        -   Trained on massive corpora to capture semantic relationships
        -   "Similar contexts → similar vectors"
        
        -   **Word2Vec (Static Embeddings - 2013):**
            -   Breakthrough: Learn word representations from context
            -   Two algorithms: Skip-gram (predict context from word) and CBOW (predict word from context)
            -   **Key property:** Vector arithmetic captures meaning
                -   king - man + woman ≈ queen
                -   Paris - France + Italy ≈ Rome
            -   Cosine similarity measures semantic closeness
            -   **Limitation (Polysemy):** One vector per word regardless of meaning
                -   "bank" (financial) has same vector as "bank" (river) 
                -   Can't distinguish different meanings
        
        -   **BERT (Contextual Embeddings - 2018):**
            -   Revolutionary: Different vector for same word in different contexts
            -   "I deposited money at the **bank**" → financial vector
            -   "I sat by the river **bank**" → geographic vector
            -   **How it works:**
                -   Pre-trained on billions of sentences (masked language modeling)
                -   Transformer architecture processes entire sentence at once
                -   Each word's vector depends on all surrounding words
            -   **Power:** Solves polysemy, captures nuance, superior performance
            -   **Cost:** Slower (GPU recommended), larger models, more complex
        
        -   **Pros of Dense Embeddings:**
            -   ✅ Captures semantic meaning (synonyms close together)
            -   ✅ Handles unseen words (subword tokenization)
            -   ✅ Much smaller dimensions (300-768 vs 50,000+)
            -   ✅ State-of-the-art accuracy on most NLP tasks
        
        -   **Cons of Dense Embeddings:**
            -   ❌ Slower to compute (especially BERT)
            -   ❌ Requires more resources (GPU for BERT)
            -   ❌ Less interpretable (what does dimension 47 mean?)
            -   ❌ More complex to implement and tune

-   **Teaching Tips:**
    -   **Draw timeline on board:** Show 1990s → 2013 → 2018 evolution
    -   **Visualize vectors:** Sketch sparse (mostly zeros) vs dense (all filled)
    -   **Demonstrate Word2Vec magic:** Show king-man+woman=queen example live
    -   **BERT analogy:** "Word2Vec is like a dictionary—one definition per word. BERT is like reading in context—'bank' changes meaning based on sentence"
    -   **Comparison table:** Create side-by-side of all 4 methods (students love tables)
    -   **Address skepticism:** "Why learn old methods if BERT is best?" → Speed, cost, interpretability matter in production

---

## 3. **Lab Part 1: Traditional Methods (CountVectorizer & TF-IDF)**
**(Time: ~25 minutes, 10 min intro + 15 min hands-on)**

-   **Purpose:** Students implement sparse methods with scikit-learn, establishing a baseline for comparison.

-   **Lab Overview:**
    -   **Dataset:** IMDB movie reviews (25,000 train, 25,000 test)
    -   **Subset size:** Adjustable (2,000-25,000 samples based on time/resources)
    -   **Recommended:** 5,000 train, 1,000 test for 60-min session
    -   **Task:** Binary sentiment classification (positive vs negative reviews)
    -   **Methods:** CountVectorizer → Logistic Regression, TF-IDF → Logistic Regression
    -   **Goal:** Understand sparse representation mechanics, establish baseline performance (~85-87%)

-   **Step-by-Step Walkthrough:**
    
    **Step 1: Data Setup (5 minutes)**
    ```python
    from datasets import load_dataset
    
    # Load IMDB dataset
    dataset = load_dataset('imdb')
    train_df = pd.DataFrame(dataset['train'])
    test_df = pd.DataFrame(dataset['test'])
    
    # Create subset for speed
    SAMPLE_SIZE = 5000
    train_sample = train_df.sample(n=SAMPLE_SIZE, random_state=42)
    test_sample = test_df.sample(n=1000, random_state=42)
    
    X_train = train_sample['text']
    y_train = train_sample['label']  # 0=negative, 1=positive
    ```
    -   Show students: IMDB dataset auto-downloads via Hugging Face
    -   Balanced dataset: 50% positive, 50% negative
    -   Adjustable size: 2K for quick testing, 5K for good results, 25K for full dataset
    -   Real movie reviews with natural complexity
    
    **Step 2: CountVectorizer (5 minutes)**
    -   Initialize: `CountVectorizer(stop_words='english')`
    -   `stop_words='english'`: Removes "the", "is", "a" (too common, no meaning)
    -   `fit_transform(X_train)`: Learns vocabulary + transforms to vectors
    -   **Key insight:** Vocabulary size determines vector dimensions
    -   Output: Sparse matrix (scipy.sparse) - efficient storage of mostly zeros
    
    **Step 3: Train Classifier (3 minutes)**
    -   Use `LogisticRegression()` (simple, fast baseline)
    -   Could use any classifier (SVM, Naive Bayes, Random Forest)
    -   Train on vectorized text, predict on test set
    
    **Step 4: TF-IDF (5 minutes)**
    -   Nearly identical code, just swap `CountVectorizer` → `TfidfVectorizer`
    -   Emphasize: Same API, different weighting scheme
    -   Compare vocabulary and matrix shapes (same dimensions, different values)
    
    **Step 5: Analyze Results (7 minutes)**
    -   Print vocabulary: Show which words were kept
    -   Print matrix shapes: (n_samples, n_features)
    -   Discuss accuracy: Expected ~85-87% on IMDB with 5K samples
    -   **Critical point:** "Real dataset shows sparse methods work well! ~85-87% is solid baseline."
    -   Compare CountVec vs TF-IDF: TF-IDF typically 1-2% better due to weighting

-   **Common Issues:**
    -   **"Why is accuracy only 85%?"** → That's actually good! Real-world sentiment analysis on IMDB typically ranges 85-92%. This isn't a toy problem.
    -   **"Vocabulary is huge!"** → We limit to 5,000 features with max_features parameter. Full vocabulary would be 50K+.
    -   **"IMDB download slow?"** → First time downloads ~80MB. Cached after that.
    -   **"Out of memory?"** → Reduce SAMPLE_SIZE from 5000 to 2000

-   **Teaching Tips:**
    -   **Live coding:** Type this out with students, don't just show slides
    -   **Print intermediate steps:** Show vocab, show matrix, make it concrete
    -   **Emphasize interpretability:** "We can see EXACTLY which words the model uses"
    -   **Set expectations:** "These are baselines. Next methods will be much better."
    -   **Connect to theory:** "Remember: sparse = mostly zeros. Look at the matrix!"

---

## 4. **Lab Part 2: Dense Embedding Methods (Word2Vec & BERT)**
**(Time: ~35 minutes, 10 min intro + 25 min hands-on)**

-   **Purpose:** Students experience the power of pre-trained embeddings, seeing dramatic accuracy improvement despite tiny dataset.

-   **Lab Overview:**
    -   **Method 1:** Word2Vec via spaCy (static embeddings)
    -   **Method 2:** BERT via sentence-transformers (contextual embeddings)
    -   **Key learning:** Pre-training enables strong performance; contextual > static
    -   **Expected results:** Word2Vec ~83%, BERT ~90% on IMDB

-   **Step-by-Step Walkthrough:**
    
    **Step 1: Word2Vec Setup (10 minutes)**
    -   Install spaCy model: `python -m spacy download en_core_web_md`
    -   "md" = medium size (includes Word2Vec vectors)
    -   Load model: `nlp = spacy.load('en_core_web_md')`
    -   **Pre-training explanation:** This model was trained on billions of web pages
        -   It already knows "fantastic" is positive, "terrible" is negative
        -   We're just borrowing that knowledge
    
    **Step 2: Document Vectorization (7 minutes)**
    -   Word2Vec gives vectors for WORDS, not documents
    -   **Aggregation strategy:** Average all word vectors in document
    -   `doc.vector`: spaCy computes average automatically
    -   **Shape:** (n_samples, 300) - dense vectors, every value non-zero
    -   **Compare:** Sparse was (n_samples, 1000+), mostly zeros
    
    **Step 3: Word2Vec Classification (3 minutes)**
    -   Same LogisticRegression as before
    -   Train on dense 300-dim vectors
    -   Evaluate: Expected ~82-85% (underperforms TF-IDF!)
    -   **Why lower?** Averaging loses critical information like negation
    
    **Step 4: BERT Setup (8 minutes)**
    -   Install: `pip install sentence-transformers`
    -   Load model: `SentenceTransformer('all-MiniLM-L6-v2')`
    -   **Model choice:** MiniLM is small (~80MB), fast, and excellent quality
    -   Alternative: 'all-mpnet-base-v2' (larger, slower, slightly better)
    -   **First run:** Downloads model (~80MB), takes 1-2 minutes
    
    **Step 5: BERT Encoding (4 minutes)**
    -   `model.encode(texts)`: One line, returns dense vectors
    -   **Shape:** (n_samples, 384) - BERT's embedding dimension
    -   **Magic:** BERT reads ENTIRE sentence, not just averaging words
    -   Captures "not good" as negative, even though "good" is positive
    
    **Step 6: BERT Classification (3 minutes)**
    -   Train LogisticRegression on BERT vectors
    -   Evaluate: **Expect ~88-92% accuracy on IMDB!**
    -   **Why better?** Pre-training + contextual understanding
    -   Improvement over TF-IDF: ~3-5% accuracy gain
    -   Trade-off: 50-100x slower than TF-IDF

-   **Common Issues:**
    -   **"Model download failing?"** → Check internet, try different mirror
    -   **"Word2Vec accuracy still bad?"** → Expected! Averaging is crude
    -   **"BERT is slow!"** → Yes, that's the trade-off for accuracy
    -   **"100% seems too good?"** → It is! Tiny dataset + pre-training = overfitting risk

-   **Teaching Tips:**
    -   **Emphasize pre-training:** "BERT already knows language. We're just fine-tuning its knowledge to our task."
    -   **Show model downloading:** Let students see the progress bar (transparency)
    -   **Compare vector shapes:** Write on board: Sparse (1000+) vs Word2Vec (300) vs BERT (384)
    -   **Discuss averaging limitation:** "Word2Vec averages lose negation: 'not good' → neutral"
    -   **Celebrate BERT win:** But immediately discuss real-world constraints (next section)

---

## 5. **Lab Part 3: Comparative Analysis & Discussion**
**(Time: ~15 minutes)**

-   **Purpose:** Synthesize results, understand trade-offs, learn when to use which method.

-   **Comparison Table (Create Together):**

    | Method | Accuracy | Speed | Vector Size | Pre-trained | Best For |
    |--------|----------|-------|-------------|-------------|----------|
    | CountVectorizer | ~85% | ⚡ Fastest | 5000 | ❌ No | Quick baselines, keyword search |
    | TF-IDF | ~87% | ⚡ Very Fast | 5000 | ❌ No | Production baseline, IR |
    | Word2Vec | ~83% | 🏃 Fast | 300 | ✅ Yes | Document similarity |
    | BERT | 🎯 ~90% | 🐢 Slow | 384 | ✅ Yes | Production NLP, highest accuracy |

-   **Discussion Questions:**
    
    1. **"Why did sparse methods perform well (~85-87%)?"**
        -   Answer: Real dataset with 5,000 samples provides enough data
        -   Logistic Regression can learn patterns with sufficient examples
        -   TF-IDF weighting helps identify sentiment-bearing words
        -   This is actually solid baseline performance!
    
    2. **"Why did Word2Vec underperform (~83%) despite pre-training?"**
        -   Answer: Averaging destroys information
        -   "This is not good" → average(this, is, not, good) → weakly positive vector
        -   Lost negation, lost word order, lost emphasis
        -   Static embeddings can't capture sentence-level meaning
    
    3. **"How did BERT achieve ~90%?"**
        -   Answer: Pre-training + contextual understanding
        -   BERT saw "fantastic", "terrible", "amazing" billions of times
        -   Contextual: "not good" → negative (not neutral from averaging)
        -   Attention mechanism preserves relationships between words
    
    4. **"Is ~90% accuracy realistic?"**
        -   Answer: Yes! This is state-of-the-art for IMDB
        -   Human agreement on sentiment: ~85-90%
        -   Some reviews genuinely ambiguous or mixed
        -   With full 25K training: BERT reaches ~91-93%

-   **Real-World Trade-offs:**
    -   **Speed vs Accuracy:** TF-IDF = 0.01s, BERT = 0.5s per document
        -   Real-time chatbot? TF-IDF might be better despite 5% accuracy loss
        -   Offline analysis? BERT's accuracy worth the wait
    
    -   **Cost vs Performance:** BERT requires GPU for production scale
        -   1 GPU server = $500/month (AWS)
        -   TF-IDF = $50/month CPU server
        -   Is 10% accuracy gain worth 10x cost? Depends on business impact
    
    -   **Interpretability vs Accuracy:** TF-IDF shows exact words used
        -   Legal/medical domains often require explainability
        -   BERT is black box (can't easily explain why it predicted X)

-   **Teaching Tips:**
    -   **Fill table together:** Don't present finished table, build with students
    -   **Use real scenarios:** "You're building X, which method would you choose?"
    -   **Emphasize context matters:** No universal "best" method
    -   **Address BERT hype:** "BERT isn't always the answer. Sometimes TF-IDF is smarter choice."
    -   **Preview next labs:** "Next: We'll use BERT properly with larger datasets"

---

## 6. **Real-World Considerations for Embedding Selection**
**(Time: ~10 minutes)**

-   **Purpose:** Ground theoretical knowledge in practical decision-making.

-   **Talking Points:**
    
    -   **The Question:** "Why not always use BERT?"
        -   Answer: Real-world constraints beyond accuracy
        -   Engineering is about trade-offs, not perfection
    
    -   **Decision Framework:**
        
        **Use TF-IDF when:**
        -   Speed is critical (real-time, high throughput)
        -   Interpretability required (legal, medical)
        -   Simple task (keyword matching, document search)
        -   Limited budget (CPU-only infrastructure)
        -   Example: Log analysis, document deduplication
        
        **Use Word2Vec when:**
        -   Need semantic understanding but not context
        -   Faster than BERT, smarter than TF-IDF (middle ground)
        -   Good for: Document clustering, basic similarity
        -   Less common now (BERT has gotten faster)
        
        **Use BERT when:**
        -   Accuracy is paramount (customer-facing product)
        -   True language understanding needed (sentiment, Q&A)
        -   Budget allows GPU inference
        -   Latency acceptable (< 500ms per request)
        -   Example: Chatbots, content moderation, translation
    
    -   **Real-World Example:** Customer Support Ticket Routing
        -   **Initial system:** TF-IDF (fast, cheap, 75% accuracy)
        -   **Problem:** 25% misrouted → customer frustration
        -   **Upgrade:** BERT (slower, expensive, 93% accuracy)
        -   **Result:** Fewer escalations, happier customers, ROI justified
        -   **Alternative considered:** Fine-tuned smaller BERT (compromise)
    
    -   **Production Optimizations:**
        -   **BERT too slow?** Options:
            1. Distillation: Train smaller model to mimic BERT (DistilBERT)
            2. Quantization: Reduce precision (32-bit → 8-bit)
            3. ONNX Runtime: Optimize inference speed
            4. Caching: Pre-compute embeddings for common queries
        -   **Cost too high?**
            1. Start with TF-IDF, upgrade later if needed
            2. Use BERT only for hard cases (hybrid approach)
            3. Batch processing instead of real-time

-   **Teaching Tips:**
    -   **Poll students:** "You're building a search engine. Which method?" (Get opinions)
    -   **Real numbers:** "$500/month GPU vs $50/month CPU - is 10% accuracy worth it?"
    -   **Emphasize pragmatism:** "Perfect is the enemy of good"
    -   **Career advice:** "Understanding these trade-offs makes you valuable engineer"
    -   **Preview Unit 4:** "AI Engineering will cover production deployment in depth"

---

## 7. **Wrap-Up and Reflection**
**(Time: ~10 minutes)**

-   **Key Takeaways:**
    
    -   Text representation has evolved from simple counting (BoW) to sophisticated contextual understanding (BERT), with each method representing different trade-offs between speed, accuracy, and complexity—sparse methods are fast and interpretable but lose meaning, while dense embeddings capture semantics with Word2Vec offering vector arithmetic and BERT solving polysemy through context.
    
    -   Pre-training is the secret to BERT's power: training on billions of sentences gives it language understanding before seeing any task-specific data, enabling impressive performance even with tiny training sets (our 6-example demo achieved 100% because BERT already knew what "fantastic" and "terrible" mean).
    
    -   Real-world method selection depends on constraints beyond accuracy: TF-IDF excels in speed-critical applications (milliseconds), Word2Vec offers a semantic middle ground, and BERT delivers state-of-the-art results when accuracy justifies the computational cost—understanding when to use which method based on latency, budget, and interpretability requirements separates good engineers from great ones.

-   **Reflection Questions:**
    
    1. **"BERT achieved ~90% accuracy vs TF-IDF's ~87%. Is 3% improvement worth 50x slower speed?"**
        -   Answer: Depends on application!
        -   Customer-facing product where accuracy matters? Yes
        -   Internal tool for quick filtering? Maybe not
        -   Cost-benefit analysis: accuracy gain vs infrastructure cost
    
    2. **"What's the key difference between Word2Vec's 'bank' vector vs BERT's?"**
        -   Word2Vec: One static vector regardless of context
        -   BERT: Different vector depending on sentence
        -   "River bank" vs "Financial bank" → different BERT vectors, same Word2Vec vector
    
    3. **"Boss asks: Find all customer reviews mentioning 'product quality'. TF-IDF or BERT?"**
        -   Answer: TF-IDF (or even simpler keyword search)
        -   Exact keyword matching, no semantic understanding needed
        -   TF-IDF is 100x faster, good enough for this task
        -   BERT overkill (and slower) for simple keyword matching

-   **Next Steps:** 
    -   Lab 3.2 will explore pre-built Hugging Face pipelines for common tasks
    -   Lab 3.3 will build a text summarizer
    -   Lab 3.4 will compare different model architectures
    -   Unit 3 progression: Representations → Pipelines → Applications → Architecture Comparison

---

## **Additional Instructor Notes**

### Pre-Lab Checklist:

Students should:
- [ ] Have Python 3.8+ installed
- [ ] Install packages: `scikit-learn`, `spacy`, `sentence-transformers`, `pandas`, `datasets`
- [ ] Download spaCy model: `python -m spacy download en_core_web_md`
- [ ] Have stable internet (for BERT model download and IMDB dataset)
- [ ] ~2GB free disk space (for models and dataset)

### Important Reminders:

- **Real dataset context:** 85-90% accuracy is excellent on IMDB, not "only 85%"
- **Pre-training emphasis:** Key to understanding modern NLP's success
- **Trade-offs matter:** No "best" method, only "best for this situation"
- **BERT isn't magic:** It's powerful but has real costs (speed, infrastructure)
- **Sample size flexibility:** Adjust 2K-25K based on available time

### Demo Ideas:

1. **Live vocabulary inspection:** Show what CountVectorizer keeps/drops
2. **Vector similarity demo:** Show cosine similarity of Word2Vec vectors
3. **BERT context demo:** Same word, different sentences, different vectors
4. **Speed comparison:** Time all 4 methods on 1000 documents

### Extension Topics:

- Subword tokenization (BPE, WordPiece)
- Sentence-BERT vs base BERT
- Fine-tuning BERT on custom data
- Other embeddings (ELMo, GPT embeddings)
- Cross-lingual embeddings

### Troubleshooting:

| Problem | Solution |
|---------|----------|
| spaCy model won't download | Check internet, use `pip install https://...` direct URL |
| BERT download fails | Clear cache (`~/.cache/huggingface`), retry |
| Memory error with BERT | Use smaller model ('all-MiniLM-L6-v2' vs 'bert-base') |
| Slow BERT inference | Batch encoding: `model.encode(texts, batch_size=32)` |

---

## **Session Resources**

### Essential:
- [Sentence-Transformers Documentation](https://www.sbert.net/)
- [spaCy Vectors Tutorial](https://spacy.io/usage/vectors-similarity)
- [scikit-learn Text Feature Extraction](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction)

### Deep Dives:
- [The Illustrated Word2Vec (Jay Alammar)](https://jalammar.github.io/illustrated-word2vec/)
- [The Illustrated BERT (Jay Alammar)](https://jalammar.github.io/illustrated-bert/)
- [BERT Paper (Devlin et al. 2018)](https://arxiv.org/abs/1810.04805)

### Videos:
- [Word Embeddings - Stanford CS224N](https://www.youtube.com/watch?v=8rXD5-xhemo)
- [BERT Explained - CodeEmporium](https://www.youtube.com/watch?v=xI0HHN5XKDo)

This comprehensive session bridges traditional NLP and modern deep learning, giving students the historical context and practical skills to make informed decisions about text representation in real-world applications.
