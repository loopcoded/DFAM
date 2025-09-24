import pandas as pd
from textblob import TextBlob  # or use VADER for crypto news

# Load your file
df = pd.read_csv('data/crypto_news_filtered.csv')

# Combine 'title' and 'text' if needed
if 'title' in df.columns and 'text' in df.columns:
    df['text_full'] = df['title'].fillna('') + ". " + df['text'].fillna('')
    target_col = 'text_full'
elif 'title' in df.columns:
    target_col = 'title'
else:
    target_col = 'text'

# Add numeric sentiment score
def analyze_sentiment(txt):
    polarity = TextBlob(str(txt)).sentiment.polarity
    if polarity > 0.1:
        return 1
    elif polarity < -0.1:
        return -1
    else:
        return 0

df['sentiment_score'] = df[target_col].apply(analyze_sentiment)

# Final agent-ready DataFrame
df_ready = df[[target_col, 'sentiment_score']]
df_ready = df_ready.rename(columns={target_col: 'text'})
df_ready.to_csv('sentiment_agent_input.csv', index=False)
