import glob
from PIL import Image, ImageEnhance

files = glob.glob('figures/*.png')
for f in files:
    try:
        # Convert to Grayscale
        img = Image.open(f).convert('L')
        
        # Increase contrast heavily to make it 'minimalist'
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(2.0)
        
        # Optional: convert to purely black and white
        # img = img.point(lambda x: 0 if x < 128 else 255, '1')
        
        img.save(f)
        print(f"Successfully converted {f} to minimalist B&W")
    except Exception as e:
        print(f"Error processing {f}: {e}")
