# generate_data.py
import pandas as pd
import numpy as np

# Set random seed so we get same results each time
np.random.seed(42)

# Number of samples
n_samples = 50000

print(f"Generating {n_samples} samples of social media ad data...")

# Create simple features (all numbers for easy understanding)
age = np.random.randint(18, 61, n_samples)
gender = np.random.randint(0, 2, n_samples)  # 0=Male, 1=Female
time_spent = np.random.randint(1, 61, n_samples)
has_video = np.random.randint(0, 2, n_samples)  # 0=No, 1=Yes
has_discount = np.random.randint(0, 2, n_samples)  # 0=No, 1=Yes
platform = np.random.randint(0, 3, n_samples)  # 0=Facebook, 1=Instagram, 2=Twitter
device = np.random.randint(0, 3, n_samples)  # 0=Mobile, 1=Desktop, 2=Tablet
prev_clicks = np.random.randint(0, 21, n_samples)
ad_position = np.random.randint(0, 3, n_samples)  # 0=Top, 1=Middle, 2=Bottom

# Calculate click based on points system (UPDATED FOR 95%+ ACCURACY)
clicked = np.zeros(n_samples)

for i in range(n_samples):
    points = 0
    
    # Age rule (INCREATED)
    if age[i] < 30:
        points = points + 30      # Was 20
    elif age[i] > 50:
        points = points - 15      # Was -10
    else:
        points = points + 5       # Added
    
    # Gender rule
    if gender[i] == 1:
        points = points + 8       # Was 5
    
    # Time spent rule (INCREASED)
    if time_spent[i] > 40:
        points = points + 35      # Was 25
    elif time_spent[i] > 25:
        points = points + 20      # Was 10
    elif time_spent[i] > 10:
        points = points + 8
    else:
        points = points - 12      # Was -5
    
    # Video rule (INCREASED)
    if has_video[i] == 1:
        points = points + 28      # Was 20
    else:
        points = points - 15      # Was -10
    
    # Discount rule (MOST IMPORTANT - INCREASED)
    if has_discount[i] == 1:
        points = points + 45      # Was 30
    else:
        points = points - 20      # Was -10
    
    # Platform rule (INCREASED)
    if platform[i] == 1:  # Instagram
        points = points + 22      # Was 15
    elif platform[i] == 0:  # Facebook
        points = points + 12      # Was 5
    else:  # Twitter
        points = points + 3
    
    # Device rule (INCREASED)
    if device[i] == 0:  # Mobile
        points = points + 22      # Was 15
    elif device[i] == 1:  # Desktop
        points = points + 10      # Was 5
    else:  # Tablet
        points = points + 6       # Was 2
    
    # Previous clicks rule (INCREASED)
    if prev_clicks[i] > 12:
        points = points + 22      # Was 15
    elif prev_clicks[i] > 7:
        points = points + 15      # Was 8
    elif prev_clicks[i] > 3:
        points = points + 8       # Was 3
    else:
        points = points - 8       # Added penalty
    
    # Ad position rule (INCREASED)
    if ad_position[i] == 0:  # Top
        points = points + 22      # Was 15
    elif ad_position[i] == 1:  # Middle
        points = points + 10      # Was 5
    else:  # Bottom
        points = points - 18      # Was -8
    
    # Decision: Click if points > 35 (LOWERED for wider gap)
    if points > 35:               # Was 40
        clicked[i] = 1
    else:
        clicked[i] = 0

# Create DataFrame
data = pd.DataFrame({
    'age': age,
    'gender': gender,
    'time_spent': time_spent,
    'has_video': has_video,
    'has_discount': has_discount,
    'platform': platform,
    'device': device,
    'prev_clicks': prev_clicks,
    'ad_position': ad_position,
    'clicked': clicked
})

# Save to CSV
data.to_csv('social_media_ads.csv', index=False)

print("Data generation complete!")
print(f"Total samples: {len(data)}")
print(f"Click rate: {clicked.mean()*100:.1f}%")
print(f"Clicks: {clicked.sum():,} | No clicks: {n_samples - clicked.sum():,}")
print("\nFirst 5 rows:")
print(data.head())