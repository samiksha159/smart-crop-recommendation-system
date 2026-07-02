from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model
model = pickle.load(open("model/model.pkl", "rb"))

# Load encoders
le_taluka = pickle.load(open("model/le_taluka.pkl", "rb"))
le_soil = pickle.load(open("model/le_soil.pkl", "rb"))
le_season = pickle.load(open("model/le_season.pkl", "rb"))
le_crop = pickle.load(open("model/le_crop.pkl", "rb"))
le_variety = pickle.load(open("model/le_variety.pkl", "rb"))
le_fertilizer = pickle.load(open("model/le_fertilizer.pkl", "rb"))


@app.route('/')
def home():
    return render_template("home.html")


@app.route('/recommendations', methods=["GET", "POST"])
def recommendations():

    crop = variety = fertilizer = None

    if request.method == "POST":
        taluka = request.form["taluka"]
        soil = request.form["soil"]
        season = request.form["season"]

        input_data = np.array([[ 
            le_taluka.transform([taluka])[0],
            le_soil.transform([soil])[0],
            le_season.transform([season])[0]
        ]])

        prediction = model.predict(input_data)

        crop = le_crop.inverse_transform([prediction[0][0]])[0]
        variety = le_variety.inverse_transform([prediction[0][1]])[0]
        fertilizer = le_fertilizer.inverse_transform([prediction[0][2]])[0]

    return render_template(
        "recommendations.html",
        talukas=le_taluka.classes_,
        soils=le_soil.classes_,
        seasons=le_season.classes_,
        crop=crop,
        variety=variety,
        fertilizer=fertilizer
    )


# ✅ UPDATED MARKET ROUTE (Dynamic Data)
@app.route('/market')
def market():

    markets = [
        # Karveer Taluka
        {
            "taluka": "Karveer",
            "name": "Kolhapur APMC Market Yard",
            "crops": "Sugarcane, Rice, Soybean",
            
            "map": "https://www.google.com/maps?q=Kolhapur+APMC"
        },
        {
            "taluka": "Karveer",
            "name": "Shahupuri Market",
            "crops": "Vegetables, Fruits",
            
            "map": "https://www.google.com/maps?q=Shahupuri+Kolhapur"
        },

        # Hatkanangale Taluka
        {
            "taluka": "Hatkanangale",
            "name": "Hatkanangale Market Yard",
            "crops": "Sugarcane, Jowar",
            "map": "https://www.google.com/maps?q=Hatkanangale"
        },
        {
            "taluka": "Hatkanangale",
            "name": "Ichalkaranji Market",
            "crops": "Cotton, Vegetables",
            "map": "https://www.google.com/maps?q=Ichalkaranji"
        },

        # Shirol Taluka
        {
            "taluka": "Shirol",
            "name": "Shirol Market Yard",
            "crops": "Wheat, Tur",
            
            "map": "https://www.google.com/maps?q=Shirol"
        },
        {
            "taluka": "Shirol",
            "name": "Kurundwad Market",
            "crops": "Sugarcane, Vegetables",
            
            "map": "https://www.google.com/maps?q=Kurundwad"
        },
       
        {
            "taluka": "Karveer", 
            "name": "Kolhapur APMC Market Yard", 
            "crops": "Sugarcane, Rice, Soybean",  
            "map": "https://www.google.com/maps?q=Kolhapur+APMC"},

        {"taluka": "Karveer", 
         "name": "Shahupuri Market", 
         "crops": "Fruits, Vegetables", 
         "map": "https://www.google.com/maps?q=Shahupuri+Kolhapur"},

        # Hatkanangale
        {"taluka": "Hatkanangale", 
         "name": "Hatkanangale Market Yard",
         "crops": "Sugarcane, Jowar", 
         "map": "https://www.google.com/maps?q=Hatkanangale"},

        {"taluka": "Hatkanangale", 
         "name": "Ichalkaranji Market", 
         "crops": "Cotton, Vegetables", 
         "map": "https://www.google.com/maps?q=Ichalkaranji"},

        # Shirol
        {"taluka": "Shirol", "name": "Shirol Market Yard", "crops": "Wheat, Tur",  "map": "https://www.google.com/maps?q=Shirol"},
        {"taluka": "Shirol", "name": "Kurundwad Market", "crops": "Sugarcane, Vegetables",  "map": "https://www.google.com/maps?q=Kurundwad"},

        # Gadhinglaj
        {"taluka": "Gadhinglaj", "name": "Gadhinglaj Market", "crops": "Groundnut, Maize", "map": "https://www.google.com/maps?q=Gadhinglaj"},
        {"taluka": "Gadhinglaj", "name": "Nesari Market", "crops": "Turmeric, Paddy",  "map": "https://www.google.com/maps?q=Nesari"},

        # Chandgad
        {"taluka": "Chandgad", "name": "Chandgad Market", "crops": "Rice, Ragi",  "map": "https://www.google.com/maps?q=Chandgad"},
        {"taluka": "Chandgad", "name": "Ajara Market", "crops": "Spices, Vegetables",  "map": "https://www.google.com/maps?q=Ajara"},

        # Radhanagari
        {"taluka": "Radhanagari", "name": "Radhanagari Market", "crops": "Rice, Sugarcane",  "map": "https://www.google.com/maps?q=Radhanagari"},
        {"taluka": "Radhanagari", "name": "Dajipur Market", "crops": "Forest Produce, Honey",  "map": "https://www.google.com/maps?q=Dajipur"},

        # Kagal
        {"taluka": "Kagal", "name": "Kagal Market Yard", "crops": "Sugarcane, Groundnut",  "map": "https://www.google.com/maps?q=Kagal"},
        {"taluka": "Kagal", "name": "Sidhnerli Market", "crops": "Maize, Vegetables",  "map": "https://www.google.com/maps?q=Sidhnerli"},

        # Bhudargad
        {"taluka": "Bhudargad", "name": "Gargoti Market", "crops": "Rice, Nachni",  "map": "https://www.google.com/maps?q=Gargoti"},
        {"taluka": "Bhudargad", "name": "Mudhal Titta Market", "crops": "Vegetables, Pulses", "map": "https://www.google.com/maps?q=Mudhal+Titta"},

        # Ajara
        {"taluka": "Ajara", "name": "Ajara Market Yard", "crops": "Rice, Vegetables", "map": "https://www.google.com/maps?q=Ajara"},
        {"taluka": "Ajara", "name": "Uttur Market", "crops": "Spices, Paddy",  "map": "https://www.google.com/maps?q=Uttur"}

    ]

    return render_template("market.html", markets=markets)
    


@app.route('/contact')
def contact():
    return render_template("contact.html")


if __name__ == "__main__":
    app.run(debug=True)