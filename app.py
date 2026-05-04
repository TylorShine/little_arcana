import os
import sys
from flask import Flask, render_template

# Add the current directory to sys.path so we can import modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
from core.agent import LittleArcanaAgent
from core.config import LittleArcanaConfig
from api.routes import api_bp

# Load environment variables
load_dotenv()

app = Flask(__name__)

# Initialize Agent globally
def init_agent():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("WARNING: OPENAI_API_KEY is missing in environment variables.")
        
    config = LittleArcanaConfig(
        openai_api_key=api_key or "dummy_key",
        openai_base_url=os.getenv("OPENAI_BASE_URL"),
        model_name=os.getenv("OPENAI_MODEL_NAME", "gpt-4o-mini"),
        embedding_model_name=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    )
    return LittleArcanaAgent(config)

try:
    agent = init_agent()
    app.config['AGENT'] = agent
except Exception as e:
    print(f"Failed to initialize agent: {e}")
    app.config['AGENT'] = None

app.register_blueprint(api_bp, url_prefix='/api')

@app.route('/')
def index():
    return render_template('index.html')

if __name__ == '__main__':
    # Run the Flask app
    # app.run(host='0.0.0.0', port=5000, debug=True)
    app.run(host='0.0.0.0', port=5001, use_reloader=False)
