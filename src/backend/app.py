from flask import Flask, request, jsonify
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.models.decision_engine import DecisionEngine

app = Flask(__name__)
engine = DecisionEngine()

@app.route('/')
def home():
    return """
    <html>
        <head>
            <title>AI Stock Prediction API</title>
            <style>
                body { font-family: Arial, sans-serif; text-align: center; padding-top: 50px; background-color: #0e1117; color: white; }
                a { color: #ff4b4b; text-decoration: none; font-size: 20px; border: 1px solid #ff4b4b; padding: 10px 20px; border-radius: 5px; }
                a:hover { background-color: #ff4b4b; color: white; }
            </style>
        </head>
        <body>
            <h1>Backend API is Running Successfully! ✅</h1>
            <p>This is the server that processes predictions.</p>
            <p>To see the User Interface, please visit the Dashboard:</p>
            <br>
            <a href="http://localhost:8501" target="_blank">Go to Streamlit Dashboard ➡️</a>
        </body>
    </html>
    """

@app.route('/predict', methods=['GET'])
def predict():
    ticker = request.args.get('ticker', 'AAPL')
    risk = request.args.get('risk', 'Medium')
    
    try:
        result = engine.analyze_stock(ticker, risk)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
