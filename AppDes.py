import streamlit as st
import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image
import torchvision.transforms as transforms

# --- Device ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Model Definition ---
class BetterFishCNN(nn.Module):
    def __init__(self):
        super(BetterFishCNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.3),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.3),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.3)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 11)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# --- Load Model ---
model = BetterFishCNN().to(device)
checkpoint = torch.load("better_fish_detect_B8_1.pth", map_location=device) # path to your .pth file
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# --- Class Names ---
class_names = [
    'Black Rohu','Catla','Common Carp','Grass Carp','Mirror Carp',
    'Mrigal','Nile Tilapia','Others','Rohu','Silver Carp','Striped Catfish'
]

# --- Image Transform ---
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])

# --- Fish Info (Bangla) ---
fish_info = {
    0: {"name_bn":"কালো রুই","scientific":"Labeo rohita (Black variant)",
        "desc":"কালো রুই রুই মাছের একটি গাঢ় বর্ণের ভ্যারিয়েন্ট। এটি দ্রুত বৃদ্ধি পায় এবং মিঠা পানির নদী, হাওর ও পুকুরে বাস করে।",
        "habitat":"নদী, হাওর, পুকুর ও জলাধার","diet":"শৈবাল, প্ল্যাঙ্কটন, উদ্ভিদজাত খাবার","breeding_season":"বর্ষাকাল (জুন–আগস্ট)"},
    1: {"name_bn":"কাতলা","scientific":"Catla catla",
        "desc":"কাতলা মাছের মাথা বড় ও মুখ চওড়া। এটি পানির উপরের স্তরে খাবার খোঁজে এবং দ্রুত বৃদ্ধি পায়।",
        "habitat":"নদী, পুকুর, হাওর","diet":"প্ল্যাঙ্কটন ও ভাসমান উদ্ভিদ","breeding_season":"বর্ষাকাল (জুন–আগস্ট)"},
    2: {"name_bn":"সাধারণ কার্প","scientific":"Cyprinus carpio",
        "desc":"সাধারণ কার্প বিদেশি প্রজাতি হলেও বাংলাদেশে ব্যাপকভাবে চাষ হয় এবং বিভিন্ন পরিবেশে সহজে মানিয়ে নিতে পারে।",
        "habitat":"পুকুর, খাল, বিল","diet":"কাদা, শৈবাল, ছোট জলজ প্রাণী","breeding_season":"এপ্রিল–জুলাই"},
    3: {"name_bn":"ঘাস কার্প","scientific":"Ctenopharyngodon idella",
        "desc":"ঘাস কার্প মূলত ঘাসজাতীয় উদ্ভিদ খায় এবং জলাশয়ের আগাছা নিয়ন্ত্রণে ব্যবহৃত হয়।",
        "habitat":"পুকুর, হাওর, নদী","diet":"ঘাস ও জলজ উদ্ভিদ","breeding_season":"এপ্রিল–জুলাই"},
    4: {"name_bn":"মিরর কার্প","scientific":"Cyprinus carpio var. specularis",
        "desc":"মিরর কার্পের শরীরে বড় বড় আঁশ থাকে যা আয়নার মতো চকচক করে। এটি দ্রুত বৃদ্ধি পায় এবং চাষে জনপ্রিয়।",
        "habitat":"পুকুর, খাল, বিল","diet":"কাদা, শৈবাল, ছোট জলজ প্রাণী","breeding_season":"এপ্রিল–জুলাই"},
    5: {"name_bn":"মৃগেল","scientific":"Cirrhinus cirrhosus",
        "desc":"মৃগেল মাছ তলদেশে খাবার খোঁজে এবং রুই-কাতলার সঙ্গে মিশ্র চাষে রাখা হয়।",
        "habitat":"নদী, পুকুর, হাওর","diet":"কাদা ও ছোট জলজ প্রাণী","breeding_season":"জুন–আগস্ট"},
    6: {"name_bn":"তেলাপিয়া","scientific":"Oreochromis niloticus",
        "desc":"তেলাপিয়া দ্রুত বৃদ্ধি পায় এবং সারা বছর চাষযোগ্য।",
        "habitat":"পুকুর, খাল, জলাধার","diet":"শৈবাল ও প্ল্যাঙ্কটন","breeding_season":"সারা বছর"},
    7: {"name_bn":"অন্যান্য (মাছ নয়)","scientific":"N/A",
        "desc":"এই শ্রেণিটি মাছ নয় এমন যেকোনো ছবি শনাক্ত করার জন্য ব্যবহৃত হয়।",
        "habitat":"প্রযোজ্য নয়","diet":"প্রযোজ্য নয়","breeding_season":"প্রযোজ্য নয়"},
    8: {"name_bn":"রুই","scientific":"Labeo rohita",
        "desc":"রুই বাংলাদেশের অন্যতম জনপ্রিয় মাছ। এর মাংস সুস্বাদু ও পুষ্টিকর।",
        "habitat":"নদী, পুকুর, হাওর","diet":"শৈবাল ও উদ্ভিদজাত খাবার","breeding_season":"জুন–আগস্ট"},
    9: {"name_bn":"সিলভার কার্প","scientific":"Hypophthalmichthys molitrix",
        "desc":"সিলভার কার্প পানির উপরের স্তরে থাকে এবং দ্রুত বৃদ্ধি পায়।",
        "habitat":"পুকুর, হাওর, নদী","diet":"ফাইটোপ্ল্যাঙ্কটন","breeding_season":"এপ্রিল–জুলাই"},
    10: {"name_bn":"পাঙ্গাস","scientific":"Pangasianodon hypophthalmus",
         "desc":"পাঙ্গাস দ্রুত বৃদ্ধি পায় এবং বাণিজ্যিক চাষে অত্যন্ত জনপ্রিয়।",
         "habitat":"পুকুর, নদী, জলাধার","diet":"ছোট মাছ ও প্ল্যাঙ্কটন","breeding_season":"জুন–আগস্ট"}
}

# --- Streamlit UI ---
st.title("মাছের প্রজাতি শনাক্তকরণ সিস্টেম")
uploaded_file = st.file_uploader("একটি মাছের ছবি আপলোড করুন", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="আপলোডকৃত ছবি", use_column_width=True)

    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)[0]
        _, predicted = torch.max(outputs, 1)

    st.markdown(f"### শনাক্তকৃত মাছ: **{fish_info[predicted.item()]['name_bn']}**")

    st.bar_chart({class_names[i]: probs[i].item() for i in range(len(class_names))})

    info = fish_info[predicted.item()]
    st.subheader("মাছের বিস্তারিত তথ্য")
    st.write(f"**নাম:** {info['name_bn']}")
    st.write(f"**বৈজ্ঞানিক নাম:** {info['scientific']}")
    st.write(f"**বর্ণনা:** {info['desc']}")
    st.write(f"**বাসস্থান:** {info['habitat']}")
    st.write(f"**খাদ্যাভ্যাস:** {info['diet']}")
    st.write(f"**প্রজনন মৌসুম:** {info['breeding_season']}")
