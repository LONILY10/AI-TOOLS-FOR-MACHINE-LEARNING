# TASK 3: NLP WITH SPACY - NAMED ENTITY RECOGNITION & SENTIMENT

# 1. Install and import spaCy
!pip install spacy
import spacy

# 2. Download the small English model and load it
!python -m spacy download en_core_web_sm
nlp = spacy.load("en_core_web_sm")

# 3. Sample product reviews (you can replace these with any text)
reviews = [
    "I absolutely love my new iPhone from Apple. The camera is amazing!",
    "This Samsung Galaxy tablet is terrible and keeps freezing.",
    "My Google Pixel phone works perfectly with Android software.",
    "The Microsoft Surface laptop broke after just one week of use.",
    "Sony headphones have incredible sound quality and battery life."
]

# 4. Analyze each review
print("PRODUCT REVIEW ANALYSIS:")
print("=" * 50)

for i, review in enumerate(reviews, 1):
    print(f"\nReview {i}: {review}")
    
    # Process the text with spaCy
    doc = nlp(review)
    
    # Extract entities (product names, brands, organizations)
    entities = [(ent.text, ent.label_) for ent in doc.ents]
    print(f"Extracted Entities: {entities}")
    
    # Simple rule-based sentiment analysis
    positive_words = ['love', 'amazing', 'perfectly', 'incredible', 'great', 'excellent']
    negative_words = ['terrible', 'broke', 'freezing', 'bad', 'horrible']
    
    positive_count = sum(1 for word in positive_words if word in review.lower())
    negative_count = sum(1 for word in negative_words if word in review.lower())
    
    if positive_count > negative_count:
        sentiment = "POSITIVE"
    elif negative_count > positive_count:
        sentiment = "NEGATIVE"
    else:
        sentiment = "NEUTRAL"
    
    print(f"Sentiment: {sentiment} (Positive words: {positive_count}, Negative words: {negative_count})")
    print("-" * 30)
