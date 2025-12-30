# ml_service/app.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle
import os

app = Flask(__name__)
CORS(app)

class ContentBasedRecommender:
    """
    Content-Based Recommendation System
    Sử dụng cosine similarity trên product features
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.tfidf = TfidfVectorizer(max_features=100)
        self.product_features = None
        self.product_ids = None

    def prepare_features(self, products_df):
        """
        Chuẩn bị features từ products data
        """
        # One-hot encode category
        category_dummies = pd.get_dummies(products_df['categoryId'], prefix='cat')
        
        # One-hot encode brand
        brand_dummies = pd.get_dummies(products_df['brandId'], prefix='brand')
        
        # Normalize price
        price_normalized = self.scaler.fit_transform(
            products_df[['price']].fillna(products_df['price'].median())
        )
        price_df = pd.DataFrame(price_normalized, columns=['price_norm'])
        
        # TF-IDF on description
        descriptions = products_df['description'].fillna('')
        tfidf_matrix = self.tfidf.fit_transform(descriptions)
        tfidf_df = pd.DataFrame(
            tfidf_matrix.toarray(),
            columns=[f'tfidf_{i}' for i in range(tfidf_matrix.shape[1])]
        )
        
        # Combine all features
        features = pd.concat([
            category_dummies,
            brand_dummies,
            price_df,
            tfidf_df
        ], axis=1)
        
        # ✅ LƯU TÊN COLUMNS
        self.feature_names_ = features.columns.tolist()
        self.product_features = features.values
        self.product_ids = products_df['id'].values
        
        return self

    def calculate_user_profile(self, user_view_history, products_df):
        """
        Tạo user profile từ view history
        Weighted average của product features theo engagement score
        """
        viewed_products = products_df[
            products_df['id'].isin(user_view_history['productId'])
        ].copy()
        
        if len(viewed_products) == 0:
            return None
        
        # Merge với view history để lấy engagement score
        viewed_products = viewed_products.merge(
            user_view_history[['productId', 'engagementScore']],
            left_on='id',
            right_on='productId'
        )
        
        # One-hot encode category
        category_dummies = pd.get_dummies(viewed_products['categoryId'], prefix='cat')
        
        # One-hot encode brand  
        brand_dummies = pd.get_dummies(viewed_products['brandId'], prefix='brand')
        
        # Normalize price - DÙNG TRANSFORM
        price_normalized = self.scaler.transform(
            viewed_products[['price']].fillna(viewed_products['price'].median())
        )
        price_df = pd.DataFrame(price_normalized, columns=['price_norm'])
        
        # TF-IDF on description - DÙNG TRANSFORM
        descriptions = viewed_products['description'].fillna('')
        tfidf_matrix = self.tfidf.transform(descriptions)
        tfidf_df = pd.DataFrame(
            tfidf_matrix.toarray(),
            columns=[f'tfidf_{i}' for i in range(tfidf_matrix.shape[1])]
        )
        
        # Lấy all columns từ model đã train
        all_columns = []
        if hasattr(self, 'feature_names_'):
            all_columns = self.feature_names_
        else:
            # Nếu chưa có, tạo từ product_features shape
            num_features = self.product_features.shape[1] if self.product_features is not None else 0
            all_columns = [f'feature_{i}' for i in range(num_features)]
        
        # Combine features
        features = pd.concat([
            category_dummies,
            brand_dummies,
            price_df,
            tfidf_df
        ], axis=1)
        
        for col in all_columns:
            if col not in features.columns:
                features[col] = 0
        
        features = features[all_columns]
        
        # Weighted average theo engagement score
        weights = viewed_products['engagementScore'].values.reshape(-1, 1)
        weights = weights / weights.sum()  # Normalize
        
        user_profile = np.average(
            features.values,
            axis=0,
            weights=weights.flatten()
        )
        
        return user_profile
    
    def recommend(self, user_profile, exclude_product_ids=[], top_n=10):
        """
        Recommend products dựa trên user profile
        """
        if user_profile is None:
            # Cold start: return empty
            return []
        
        # Calculate cosine similarity
        similarities = cosine_similarity(
            user_profile.reshape(1, -1),
            self.product_features
        )[0]
        
        # Create result dataframe
        results = pd.DataFrame({
            'productId': self.product_ids,
            'score': similarities
        })
        
        # Exclude đã xem
        results = results[~results['productId'].isin(exclude_product_ids)]
        
        # Sort và lấy top N
        results = results.sort_values('score', ascending=False).head(top_n)
        
        return results.to_dict('records')

    def save_model(self, filepath='model.pkl'):
        """Save model"""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'scaler': self.scaler,
                'tfidf': self.tfidf,
                'product_features': self.product_features,
                'product_ids': self.product_ids,
                'feature_names_': self.feature_names_  # ✅ LƯU FEATURE NAMES
            }, f)
    
    def load_model(self, filepath='model.pkl'):
        """Load model"""
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
                self.scaler = data['scaler']
                self.tfidf = data['tfidf']
                self.product_features = data['product_features']
                self.product_ids = data['product_ids']
                self.feature_names_ = data.get('feature_names_', [])  # ✅ LOAD FEATURE NAMES
            return True
        return False

# Global recommender instance
recommender = ContentBasedRecommender()

@app.route('/train', methods=['POST'])
def train_model():
    """
    Train model với products data từ database
    """
    try:
        data = request.get_json()
        products_df = pd.DataFrame(data['products'])
        
        # Train model
        recommender.prepare_features(products_df)
        recommender.save_model()
        
        return jsonify({
            'success': True,
            'message': f'Model trained with {len(products_df)} products'
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/recommend', methods=['POST'])
def get_recommendations():
    try:
        data = request.get_json()

        print("=== RECEIVED DATA ===")
        print(f"Keys: {data.keys()}")
        print(f"Products count: {len(data.get('products', []))}")
        print(f"ViewHistory count: {len(data.get('viewHistory', []))}")
        
        if recommender.product_features is None:
            if not recommender.load_model():
                return jsonify({
                    'success': False,
                    'error': 'Model not trained yet'
                }), 400
        
        products_df = pd.DataFrame(data['products'])
        view_history_df = pd.DataFrame(data['viewHistory'])
        top_n = data.get('topN', 10)

        print("=== DATAFRAMES ===")
        print(f"products_df columns: {products_df.columns.tolist()}")
        print(f"view_history_df columns: {view_history_df.columns.tolist()}")
        print(f"products_df shape: {products_df.shape}")
        print(f"view_history_df shape: {view_history_df.shape}")
        
        user_profile = recommender.calculate_user_profile(
            view_history_df,
            products_df
        )
        
        recommendations = recommender.recommend(
            user_profile,
            exclude_product_ids=[],
            top_n=top_n
        )
        
        return jsonify({
            'success': True,
            'recommendations': recommendations
        })
        
    except Exception as e:
        print(f"=== ERROR in /recommend ===")
        print(f"Error type: {type(e).__name__}")
        print(f"Error message: {str(e)}")
        import traceback
        traceback.print_exc()

        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'model_loaded': recommender.product_features is not None
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)