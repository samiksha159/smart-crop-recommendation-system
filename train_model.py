import pandas as pd
import pickle   #save trained model & encoders
import os   #create folder for storing data    
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("dataset/kolhapur_crop_recommendation_dataset.csv")

# Create encoders
le_taluka = LabelEncoder()
le_soil = LabelEncoder()
le_season = LabelEncoder()
le_crop = LabelEncoder()
le_variety = LabelEncoder()
le_fertilizer = LabelEncoder()

# Encode inputs
df["Taluka"] = le_taluka.fit_transform(df["Taluka"])           #fit: learns mapping
df["Soil_Type"] = le_soil.fit_transform(df["Soil_Type"])       #transform: converts data
df["Season"] = le_season.fit_transform(df["Season"])

# Encode outputs
df["Crop"] = le_crop.fit_transform(df["Crop"])
df["Crop_Variety"] = le_variety.fit_transform(df["Crop_Variety"])
df["Recommended_Fertilizer"] = le_fertilizer.fit_transform(df["Recommended_Fertilizer"])

# Features and target
X = df[["Taluka", "Soil_Type", "Season"]]
y = df[["Crop", "Crop_Variety", "Recommended_Fertilizer"]]

# Train model
model = RandomForestClassifier()
model.fit(X, y)

# Create model folder if not exists
if not os.path.exists("model"):
    os.makedirs("model")            #stores trained files

# Save model
pickle.dump(model, open("model/model.pkl", "wb"))            #saves trained model into file(model.pkl)
pickle.dump(le_taluka, open("model/le_taluka.pkl", "wb"))
pickle.dump(le_soil, open("model/le_soil.pkl", "wb"))
pickle.dump(le_season, open("model/le_season.pkl", "wb"))
pickle.dump(le_crop, open("model/le_crop.pkl", "wb"))
pickle.dump(le_variety, open("model/le_variety.pkl", "wb"))
pickle.dump(le_fertilizer, open("model/le_fertilizer.pkl", "wb"))

print("✅ Model trained and saved successfully!")