#!/usr/bin/env bash
# ==============================================================================
# Hi-MambaSR — Dataset Download and Preparation Script
#
# Downloads and prepares standard super-resolution benchmarks into the
# expected directory layout (data/<DATASET>/X<SCALE>/HR and LR).
#
# Usage:
#   bash get_data.sh [OPTIONS]
#
# Options:
#   -c, --celeba     Download CelebA-HQ (256×256)
#   -s, --set14      Download Set14
#   -u, --urban100   Download Urban100
#   -r, --realsr     Download RealSR v3
#   -d, --div2k      Download DIV2K
#   -i, --imagenet   Download ImageNet DET 2017
# ==============================================================================

set -euo pipefail

# --- Download URLs ---
CELEB_URL="https://www.kaggle.com/api/v1/datasets/download/badasstechie/celebahq-resized-256x256"
SET14_URL="https://www.kaggle.com/api/v1/datasets/download/guansuo/set14dataset"
URBAN_URL="https://www.kaggle.com/api/v1/datasets/download/harshraone/urban100"
REALSR_URL="https://www.kaggle.com/api/v1/datasets/download/yashchoudhary/realsr-v3"
DIV2K_URL="https://www.kaggle.com/api/v1/datasets/download/takihasan/div2k-dataset-for-super-resolution"
IMGNET_URL="https://image-net.org/data/ILSVRC/2017/ILSVRC2017_DET.tar.gz"

DATA_DIR="data"

usage() {
    echo "Usage: $0 [-c|--celeba] [-s|--set14] [-u|--urban100] [-r|--realsr] [-d|--div2k] [-i|--imagenet]"
    echo "  -c, --celeba     Download CelebA-HQ dataset"
    echo "  -s, --set14      Download Set14 dataset"
    echo "  -u, --urban100   Download Urban100 dataset"
    echo "  -r, --realsr     Download RealSR v3 dataset"
    echo "  -d, --div2k      Download DIV2K dataset"
    echo "  -i, --imagenet   Download ImageNet dataset"
    exit 1
}

# --- Dependency check ---
for tool in curl unzip; do
    if ! command -v "$tool" &>/dev/null; then
        echo "Error: '$tool' is required but not installed." >&2
        exit 1
    fi
done

mkdir -p "$DATA_DIR"

# --- Parse arguments ---
DOWNLOAD_CELEB=false
DOWNLOAD_SET14=false
DOWNLOAD_URBAN=false
DOWNLOAD_REALSR=false
DOWNLOAD_DIV2K=false
DOWNLOAD_IMGNET=false

while [[ $# -gt 0 ]]; do
    case $1 in
        -c|--celeba)   DOWNLOAD_CELEB=true;  shift ;;
        -s|--set14)    DOWNLOAD_SET14=true;   shift ;;
        -u|--urban100) DOWNLOAD_URBAN=true;   shift ;;
        -r|--realsr)   DOWNLOAD_REALSR=true;  shift ;;
        -d|--div2k)    DOWNLOAD_DIV2K=true;   shift ;;
        -i|--imagenet) DOWNLOAD_IMGNET=true;  shift ;;
        *)             usage ;;
    esac
done

if ! $DOWNLOAD_CELEB && ! $DOWNLOAD_SET14 && ! $DOWNLOAD_URBAN && \
   ! $DOWNLOAD_REALSR && ! $DOWNLOAD_DIV2K && ! $DOWNLOAD_IMGNET; then
    usage
fi

# ==============================================================================
# CelebA-HQ
# ==============================================================================
download_celeb() {
    echo "=== Downloading CelebA-HQ ==="
    local ZIP="$DATA_DIR/celeb_a_hq.zip"

    if [[ -d "$DATA_DIR/celeb/train/X4/HR" ]]; then
        echo "  CelebA-HQ dataset already prepared, skipping."
        return 0
    fi

    if [[ ! -f "$ZIP" ]]; then
        curl -C - -L -o "$ZIP" "$CELEB_URL"
    else
        echo "  Zip already exists, skipping download."
    fi

    echo "  Extracting..."
    rm -rf "$DATA_DIR/celeb" "$DATA_DIR/celeba_hq_256"
    unzip -oq "$ZIP" "celeba_hq_256/*" -d "$DATA_DIR"

    echo "  Splitting into train / val / test..."
    python scripts/data_scripts/divide_data_celeb.py

    rm -rf "$ZIP" "$DATA_DIR/celeba_hq_256"
    echo "  Done."
}

# ==============================================================================
# Set14
# ==============================================================================
download_set14() {
    echo "=== Downloading Set14 ==="
    local ZIP="$DATA_DIR/set14dataset.zip"

    if [[ -d "$DATA_DIR/Set14/X4/LR" ]] && [[ $(find "$DATA_DIR/Set14/X4/LR" -type f | wc -l) -eq 14 ]]; then
        echo "  Set14 dataset already prepared, skipping."
        return 0
    fi

    if [[ ! -f "$ZIP" ]]; then
        curl -C - -L -o "$ZIP" "$SET14_URL"
    else
        echo "  Zip already exists, skipping download."
    fi

    echo "  Extracting..."
    rm -rf "$DATA_DIR/Set14" "$DATA_DIR/set14"
    unzip -oq "$ZIP" "Set14/*" -d "$DATA_DIR"

    echo "  Organising into HR / LR directories..."
    declare -A DIRS=(
        ["image_SRF_2"]="X2"
        ["image_SRF_3"]="X3"
        ["image_SRF_4"]="X4"
    )

    for key in "${!DIRS[@]}"; do
        mkdir -p "$DATA_DIR/Set14/${DIRS[$key]}/HR"
        mkdir -p "$DATA_DIR/Set14/${DIRS[$key]}/LR"
    done

    for key in "${!DIRS[@]}"; do
        for file in "$DATA_DIR/Set14/$key"/*; do
            [[ -e "$file" ]] || continue
            if [[ $file == *_HR.png ]]; then
                dest="$DATA_DIR/Set14/${DIRS[$key]}/HR"
                n=$(ls -1q "$dest" | wc -l)
                mv "$file" "$dest/$((n + 1)).png"
            elif [[ $file == *_LR.png ]]; then
                dest="$DATA_DIR/Set14/${DIRS[$key]}/LR"
                n=$(ls -1q "$dest" | wc -l)
                mv "$file" "$dest/$((n + 1)).png"
            fi
        done
    done

    for key in "${!DIRS[@]}"; do
        rmdir "$DATA_DIR/Set14/$key" 2>/dev/null || true
    done

    rm -f "$ZIP"
    echo "  Done."
}

# ==============================================================================
# Urban100
# ==============================================================================
download_urban() {
    echo "=== Downloading Urban100 ==="
    local ZIP="$DATA_DIR/urban100.zip"

    if [[ -d "$DATA_DIR/Urban100/X4/LR" ]] && [[ $(find "$DATA_DIR/Urban100/X4/LR" -type f | wc -l) -eq 100 ]]; then
        echo "  Urban100 dataset already prepared, skipping."
        return 0
    fi

    if [[ ! -f "$ZIP" ]]; then
        curl -C - -L -o "$ZIP" "$URBAN_URL"
    else
        echo "  Zip already exists, skipping download."
    fi

    echo "  Extracting..."
    rm -rf "$DATA_DIR/Urban100" "$DATA_DIR/urban100" "$DATA_DIR/Urban 100"
    unzip -oq "$ZIP" "Urban 100/*" -d "$DATA_DIR"

    mkdir -p "$DATA_DIR/Urban100"/{X2,X4}/{HR,LR}

    mv "$DATA_DIR/Urban 100/X2 Urban100/X2/HIGH X2 Urban"/* "$DATA_DIR/Urban100/X2/HR/"
    mv "$DATA_DIR/Urban 100/X2 Urban100/X2/LOW X2 Urban"/*  "$DATA_DIR/Urban100/X2/LR/"
    mv "$DATA_DIR/Urban 100/X4 Urban100/X4/HIGH x4 URban100"/* "$DATA_DIR/Urban100/X4/HR/"
    mv "$DATA_DIR/Urban 100/X4 Urban100/X4/LOW x4 URban100"/*  "$DATA_DIR/Urban100/X4/LR/"
    rm -rf "$DATA_DIR/Urban 100"

    echo "  Renaming files..."
    for d in "$DATA_DIR/Urban100"/{X2,X4}/{HR,LR}; do
        for file in "$d"/*; do
            [[ -e "$file" ]] || continue
            new_name=$(echo "$file" | sed -E 's/img_([0-9]+)_.*/\1.png/')
            if [[ "$file" != "$new_name" ]]; then
                mv "$file" "$new_name"
            fi
        done
    done

    rm -f "$ZIP"
    echo "  Done."
}

# ==============================================================================
# RealSR v3
# ==============================================================================
download_realsr() {
    echo "=== Downloading RealSR v3 ==="
    local ZIP="$DATA_DIR/realsr-v3.zip"

    if [[ -d "$DATA_DIR/realsr_canon/train/X4/LR" ]]; then
        echo "  RealSR v3 dataset already prepared, skipping."
        return 0
    fi

    if [[ ! -f "$ZIP" ]]; then
        curl -C - -L -o "$ZIP" "$REALSR_URL"
    else
        echo "  Zip already exists, skipping download."
    fi

    echo "  Extracting..."
    rm -rf "$DATA_DIR/realsr_canon" "$DATA_DIR/realsr_nikon" "$DATA_DIR/RealSR(V3)"
    unzip -oq "$ZIP" "RealSR(V3)/*" -d "$DATA_DIR"

    mkdir -p "$DATA_DIR/realsr_canon"/{train,test}
    mkdir -p "$DATA_DIR/realsr_nikon"/{train,test}

    declare -A DIRS=(
        ["Canon/Test/2"]="Canon/Test/X2"   ["Canon/Train/2"]="Canon/Train/X2"
        ["Canon/Test/3"]="Canon/Test/X3"   ["Canon/Train/3"]="Canon/Train/X3"
        ["Canon/Test/4"]="Canon/Test/X4"   ["Canon/Train/4"]="Canon/Train/X4"
        ["Nikon/Test/2"]="Nikon/Test/X2"   ["Nikon/Train/2"]="Nikon/Train/X2"
        ["Nikon/Test/3"]="Nikon/Test/X3"   ["Nikon/Train/3"]="Nikon/Train/X3"
        ["Nikon/Test/4"]="Nikon/Test/X4"   ["Nikon/Train/4"]="Nikon/Train/X4"
    )

    for key in "${!DIRS[@]}"; do
        mkdir -p "$DATA_DIR/RealSR(V3)/${DIRS[$key]}"/{HR,LR}
        for file in "$DATA_DIR/RealSR(V3)/$key"/*; do
            [[ -e "$file" ]] || continue
            if [[ $file == *_HR*.png ]]; then
                dest="$DATA_DIR/RealSR(V3)/${DIRS[$key]}/HR"
                n=$(ls -1q "$dest" | wc -l)
                mv "$file" "$dest/$((n + 1)).png"
            elif [[ $file == *_LR*.png ]]; then
                dest="$DATA_DIR/RealSR(V3)/${DIRS[$key]}/LR"
                n=$(ls -1q "$dest" | wc -l)
                mv "$file" "$dest/$((n + 1)).png"
            fi
        done
        rm -rf "$DATA_DIR/RealSR(V3)/$key"
    done

    mv "$DATA_DIR/RealSR(V3)/Canon/Train"/* "$DATA_DIR/realsr_canon/train/"
    mv "$DATA_DIR/RealSR(V3)/Canon/Test"/*  "$DATA_DIR/realsr_canon/test/"
    mv "$DATA_DIR/RealSR(V3)/Nikon/Train"/* "$DATA_DIR/realsr_nikon/train/"
    mv "$DATA_DIR/RealSR(V3)/Nikon/Test"/*  "$DATA_DIR/realsr_nikon/test/"

    rm -rf "$DATA_DIR/RealSR(V3)" "$ZIP"
    echo "  Done."
}

# ==============================================================================
# DIV2K
# ==============================================================================
download_div2k() {
    echo "=== Downloading DIV2K ==="
    local ZIP="$DATA_DIR/div2k.zip"

    if [[ -d "$DATA_DIR/div2k/train/X4/LR" ]]; then
        echo "  DIV2K dataset already prepared, skipping."
        return 0
    fi

    if [[ ! -f "$ZIP" ]]; then
        curl -C - -L -o "$ZIP" "$DIV2K_URL"
    elif [[ $(stat -c%s "$ZIP") -lt 1000000 ]]; then
        # If it's too small, resume it
        curl -C - -L -o "$ZIP" "$DIV2K_URL"
    else
        echo "  Zip already exists, skipping download."
    fi

    echo "  Extracting..."
    rm -rf "$DATA_DIR/div2k" "$DATA_DIR/Dataset"
    unzip -oq "$ZIP" "Dataset/*" -d "$DATA_DIR"

    mkdir -p "$DATA_DIR/div2k"/{train,test}
    mkdir -p "$DATA_DIR/Dataset"/{train,test}/{X2,X4}/{HR,LR}

    declare -A LR_DIRS=(
        ["DIV2K_train_LR_bicubic/X2"]="train/X2/LR"
        ["DIV2K_train_LR_bicubic_X4/X4"]="train/X4/LR"
        ["DIV2K_valid_LR_bicubic/X2"]="test/X2/LR"
        ["DIV2K_valid_LR_bicubic_X4/X4"]="test/X4/LR"
    )

    for key in "${!LR_DIRS[@]}"; do
        for file in "$DATA_DIR/Dataset/$key"/*; do
            [[ -e "$file" ]] || continue
            dest="$DATA_DIR/Dataset/${LR_DIRS[$key]}"
            fname=$(basename "$file")
            new_name="${fname%??.png}.png"
            mv "$file" "$dest/$new_name"
        done
    done

    for file in "$DATA_DIR/Dataset/DIV2K_train_HR"/*; do
        [[ -e "$file" ]] || continue
        fname=$(basename "$file")
        cp "$file" "$DATA_DIR/Dataset/train/X2/HR/$fname"
        cp "$file" "$DATA_DIR/Dataset/train/X4/HR/$fname"
    done

    for file in "$DATA_DIR/Dataset/DIV2K_valid_HR"/*; do
        [[ -e "$file" ]] || continue
        fname=$(basename "$file")
        cp "$file" "$DATA_DIR/Dataset/test/X2/HR/$fname"
        cp "$file" "$DATA_DIR/Dataset/test/X4/HR/$fname"
    done

    mv "$DATA_DIR/Dataset/train"/* "$DATA_DIR/div2k/train/"
    mv "$DATA_DIR/Dataset/test"/*  "$DATA_DIR/div2k/test/"
    rm -rf "$DATA_DIR/Dataset" "$ZIP"
    echo "  Done."
}

# ==============================================================================
# ImageNet
# ==============================================================================
download_imgnet() {
    echo "=== Downloading ImageNet ==="
    local TAR="$DATA_DIR/ILSVRC2017_DET.tar.gz"

    if ! command -v wget &>/dev/null; then
        echo "Error: 'wget' is required for ImageNet download." >&2
        return 1
    fi

    if [[ ! -f "$TAR" ]]; then
        wget "$IMGNET_URL" -O "$TAR"
    else
        echo "  Archive already exists, skipping download."
    fi

    echo "  Extracting (this may take a while)..."
    mkdir -p "$DATA_DIR/imgnet"
    tar -xf "$TAR" -C "$DATA_DIR/imgnet"

    for nested in "$DATA_DIR/imgnet"/*.tar; do
        tar -xf "$nested" -C "$DATA_DIR/imgnet"
    done

    echo "  Splitting into train / val / test..."
    python scripts/data_scripts/divide_data_imgnet.py

    rm -rf "$DATA_DIR/imgnet" "$TAR"
    echo "  Done."
}

# ==============================================================================
# Execute requested downloads
# ==============================================================================
echo "Starting dataset preparation..."

$DOWNLOAD_CELEB  && download_celeb
$DOWNLOAD_SET14  && download_set14
$DOWNLOAD_URBAN  && download_urban
$DOWNLOAD_REALSR && download_realsr
$DOWNLOAD_DIV2K  && download_div2k
$DOWNLOAD_IMGNET && download_imgnet

echo "All requested datasets prepared successfully."
