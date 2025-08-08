from OCL.OCL.app import *
from Llama_LoRa.app import *
from LSTM_Web_App.LSTM_Web_App.lstm_app import  lstm_bp
from PAML_Web_App.PAML_Web_App.app import paml_bp
app = Flask(__name__)
app.register_blueprint(chat_bp)
app.register_blueprint(ocl_bp)
app.register_blueprint(lstm_bp)
app.register_blueprint(paml_bp)

@app.route('/')
def home():
    return render_template('home.html')

if __name__ == "__main__":
    app.run(debug=True)