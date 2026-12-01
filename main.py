from math import ceil
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# KONFIGURASI
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PORTRAIT_PATH = BASE_DIR / "images" / "portrait.jpg"
BRANCHES_PATH = BASE_DIR / "images" / "branches.jpg"
RESULT_DIR = BASE_DIR / "results"

KERNEL_5 = np.ones((5, 5), dtype=np.uint8)
KERNEL_9 = np.ones((9, 9), dtype=np.uint8)


# ============================================================
# FUNGSI PENDUKUNG
# ============================================================

def save_image(filename: str, image: np.ndarray) -> None:
    """Menyimpan citra ke folder results."""
    output_path = RESULT_DIR / filename
    if not cv2.imwrite(str(output_path), image):
        raise OSError(f"Gagal menyimpan gambar: {output_path}")


def normalize_for_display(image: np.ndarray) -> np.ndarray:
    """Normalisasi hasil operasi agar detail mudah terlihat."""
    return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)


def read_image(image_path: Path) -> np.ndarray:
    """Membaca citra berwarna atau melaporkan path input yang bermasalah."""
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(
            f"Gambar tidak ditemukan atau tidak dapat dibaca: {image_path}"
        )
    return image


def create_silhouette(image: np.ndarray) -> np.ndarray:
    """
    Membuat siluet objek menggunakan GrabCut.
    Objek utama diasumsikan berada di dalam area gambar.
    """
    if image is None or image.ndim != 3:
        raise ValueError("Input segmentasi harus berupa citra berwarna.")

    height, width = image.shape[:2]
    if height < 3 or width < 3:
        raise ValueError("Ukuran gambar terlalu kecil untuk proses GrabCut.")

    margin_x = max(1, width // 100)
    margin_y = max(1, height // 100)

    rectangle = (
        margin_x,
        margin_y,
        max(1, width - 2 * margin_x),
        max(1, height - 2 * margin_y),
    )

    mask = np.zeros((height, width), dtype=np.uint8)
    background_model = np.zeros((1, 65), dtype=np.float64)
    foreground_model = np.zeros((1, 65), dtype=np.float64)

    cv2.grabCut(
        image,
        mask,
        rectangle,
        background_model,
        foreground_model,
        5,
        cv2.GC_INIT_WITH_RECT,
    )

    silhouette = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
        255,
        0,
    ).astype(np.uint8)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        silhouette,
        connectivity=8,
    )

    if count <= 1:
        raise RuntimeError(
            "GrabCut tidak menemukan objek. Periksa gambar input "
            "atau sesuaikan area rectangle segmentasi."
        )

    largest_component = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    result = np.where(labels == largest_component, 255, 0).astype(np.uint8)

    if cv2.countNonZero(result) == 0:
        raise RuntimeError("Hasil segmentasi siluet kosong.")

    return result


# ============================================================
# OPERASI MORFOLOGI
# ============================================================

def morphological_skeleton(image: np.ndarray) -> np.ndarray:
    """Skeletonization menggunakan erosi dan opening berulang."""
    current = np.where(image > 0, 255, 0).astype(np.uint8)
    skeleton = np.zeros_like(current)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))

    while cv2.countNonZero(current) > 0:
        opened = cv2.morphologyEx(current, cv2.MORPH_OPEN, kernel)
        difference = cv2.subtract(current, opened)
        skeleton = cv2.bitwise_or(skeleton, difference)
        current = cv2.erode(current, kernel)

    return skeleton


def zhang_suen_thinning(image: np.ndarray) -> np.ndarray:
    """Thinning biner menggunakan algoritma Zhang-Suen."""
    pixels = (image > 0).astype(np.uint8)
    changed = True

    while changed:
        changed = False

        # Dua subiterasi dilakukan berurutan sesuai algoritma Zhang-Suen.
        for step in (0, 1):
            padded = np.pad(pixels, 1, mode="constant")
            center = padded[1:-1, 1:-1]

            p2 = padded[:-2, 1:-1]   # Utara
            p3 = padded[:-2, 2:]     # Timur laut
            p4 = padded[1:-1, 2:]    # Timur
            p5 = padded[2:, 2:]      # Tenggara
            p6 = padded[2:, 1:-1]    # Selatan
            p7 = padded[2:, :-2]     # Barat daya
            p8 = padded[1:-1, :-2]   # Barat
            p9 = padded[:-2, :-2]    # Barat laut

            neighbors = (p2, p3, p4, p5, p6, p7, p8, p9)
            neighbor_count = sum(neighbors)

            transitions = sum(
                ((first == 0) & (second == 1)).astype(np.uint8)
                for first, second in zip(
                    neighbors,
                    neighbors[1:] + neighbors[:1],
                )
            )

            remove = (
                (center == 1)
                & (neighbor_count >= 2)
                & (neighbor_count <= 6)
                & (transitions == 1)
            )

            if step == 0:
                remove &= (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                remove &= (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)

            if np.any(remove):
                pixels[remove] = 0
                changed = True

    return (pixels * 255).astype(np.uint8)


def detect_skeleton_endpoints(image: np.ndarray) -> np.ndarray:
    """Mendeteksi titik ujung memakai pola Hit-or-Miss 3x3."""
    binary = (image > 0).astype(np.uint8)
    endpoint_pattern = np.array(
        [
            [-1, -1, -1],
            [-1,  1, -1],
            [-1,  1, -1],
        ],
        dtype=np.int8,
    )
    endpoints = np.zeros_like(binary)

    for rotation in range(4):
        kernel = np.rot90(endpoint_pattern, rotation).copy()
        endpoints = cv2.bitwise_or(
            endpoints,
            cv2.morphologyEx(binary, cv2.MORPH_HITMISS, kernel),
        )
        mirrored_kernel = np.fliplr(kernel).copy()
        endpoints = cv2.bitwise_or(
            endpoints,
            cv2.morphologyEx(binary, cv2.MORPH_HITMISS, mirrored_kernel),
        )

    return (endpoints * 255).astype(np.uint8)


def morphological_thickening(
    image: np.ndarray,
    iterations: int = 1,
) -> np.ndarray:
    """Menebalkan objek dengan transformasi Hit-or-Miss berarah."""
    if iterations < 1:
        raise ValueError("iterations harus minimal 1.")

    binary = (image > 0).astype(np.uint8)
    thinning_pattern = np.array(
        [
            [-1, -1, -1],
            [ 0,  1,  0],
            [ 1,  1,  1],
        ],
        dtype=np.int8,
    )
    thickening_patterns = [
        np.rot90(-thinning_pattern, rotation).copy()
        for rotation in range(4)
    ]
    thickening_patterns.extend(
        np.fliplr(pattern).copy()
        for pattern in thickening_patterns[:4]
    )

    for _ in range(iterations):
        additions = np.zeros_like(binary)
        for kernel in thickening_patterns:
            additions = cv2.bitwise_or(
                additions,
                cv2.morphologyEx(binary, cv2.MORPH_HITMISS, kernel),
            )
        binary = cv2.bitwise_or(binary, additions)

    return (binary * 255).astype(np.uint8)

def prune_skeleton(
    image: np.ndarray,
    max_branch_length: int = 8,
    max_iterations: int = 5,
) -> np.ndarray:
    """
    Menghapus cabang pendek pada skeleton.

    Cabang ditelusuri dari titik ujung menuju titik percabangan.
    Titik percabangan dipertahankan; hanya cabang dengan panjang
    tidak lebih dari max_branch_length yang dihapus.
    """
    if max_branch_length < 1:
        raise ValueError("max_branch_length harus minimal 1.")
    if max_iterations < 1:
        raise ValueError("max_iterations harus minimal 1.")

    pruned = np.where(image > 0, 255, 0).astype(np.uint8)
    height, width = pruned.shape

    def get_neighbors(y: int, x: int) -> list[tuple[int, int]]:
        points: list[tuple[int, int]] = []

        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue

                ny = y + dy
                nx = x + dx

                if 0 <= ny < height and 0 <= nx < width:
                    if pruned[ny, nx] > 0:
                        points.append((ny, nx))

        return points

    for _ in range(max_iterations):
        endpoints = detect_skeleton_endpoints(pruned)
        endpoint_positions = np.argwhere(endpoints > 0)
        remove_points: set[tuple[int, int]] = set()

        for y, x in endpoint_positions:
            start = (int(y), int(x))
            path = [start]
            previous = None
            current = start

            while True:
                neighbors = get_neighbors(*current)

                # Jika mencapai percabangan, jangan hapus titik percabangan.
                if len(neighbors) >= 3:
                    branch_pixels = path[:-1]

                    if 1 <= len(branch_pixels) <= max_branch_length:
                        remove_points.update(branch_pixels)

                    break

                next_points = [
                    point for point in neighbors
                    if point != previous
                ]

                # Jalur berakhir atau tidak dapat ditelusuri secara tunggal.
                if len(next_points) != 1:
                    break

                next_point = next_points[0]
                previous = current
                current = next_point
                path.append(current)

                # Cabang lebih panjang dari batas, sehingga dipertahankan.
                if len(path) > max_branch_length + 1:
                    break

        if not remove_points:
            break

        for y, x in remove_points:
            pruned[y, x] = 0

    return pruned


# ============================================================
# VISUALISASI HASIL
# ============================================================

def make_montage(
    items: list[tuple[str, np.ndarray]],
    output_path: Path,
) -> None:
    """Menyusun seluruh hasil menjadi satu gambar perbandingan."""
    if not items:
        raise ValueError("Tidak ada citra untuk dibuat montage.")

    columns = 4
    rows = ceil(len(items) / columns)
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(16, 4 * rows),
        squeeze=False,
    )
    flat_axes = axes.reshape(-1)

    for axis, (title, image) in zip(flat_axes, items):
        if image.ndim == 3:
            display_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            axis.imshow(display_image)
        else:
            axis.imshow(image, cmap="gray", vmin=0, vmax=255)

        axis.set_title(title, fontsize=10)
        axis.axis("off")

    for axis in flat_axes[len(items):]:
        axis.axis("off")

    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")  # pyright: ignore[reportUnknownMemberType]
    plt.close(figure)


# ============================================================
# PROGRAM UTAMA
# ============================================================

def process_portrait(image: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Jalankan operasi grayscale dan segmentasi pada foto portrait."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    _, binary_detail = cv2.threshold(
        enhanced,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    silhouette = create_silhouette(image)

    erosion = cv2.erode(gray, KERNEL_5, iterations=1)
    dilation = cv2.dilate(gray, KERNEL_5, iterations=1)
    opening = cv2.morphologyEx(gray, cv2.MORPH_OPEN, KERNEL_5)
    closing = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, KERNEL_5)
    gradient = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, KERNEL_5)
    tophat = normalize_for_display(
        cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, KERNEL_5)
    )
    blackhat = normalize_for_display(
        cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, KERNEL_5)
    )
    opening_9 = cv2.morphologyEx(gray, cv2.MORPH_OPEN, KERNEL_9)
    closing_9 = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, KERNEL_9)

    items: list[tuple[str, np.ndarray]] = [
        ("Portrait", image),
        ("Citra Biner Detail (Otsu)", binary_detail),
        ("Segmentasi (GrabCut)", silhouette),
        ("Erosion", erosion),
        ("Dilation", dilation),
        ("Opening 5x5", opening),
        ("Closing 5x5", closing),
        ("Morphological Gradient", gradient),
        ("Top Hat", tophat),
        ("Black Hat", blackhat),
        ("Opening 9x9", opening_9),
        ("Closing 9x9", closing_9),
    ]

    for index, (title, result) in enumerate(items[1:], start=1):
        filename = f"portrait_{index:02d}_{title.lower().replace(' ', '_')}.png"
        save_image(filename, result)

    return items


def process_branches(image: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Binerkan cabang berlatar putih lalu jalankan operasi kerangka."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )
    skeleton = morphological_skeleton(binary)
    thinning = zhang_suen_thinning(binary)
    hitmiss = detect_skeleton_endpoints(thinning)
    thickening = morphological_thickening(thinning)
    pruning = prune_skeleton(
        thinning,
        max_branch_length=8,
        max_iterations=5,
    )

    items: list[tuple[str, np.ndarray]] = [
        ("Objek Bercabang", image),
        ("Biner (Otsu Invers)", binary),
        ("Skeletonization", skeleton),
        ("Thinning Zhang-Suen", thinning),
        ("Hit-or-Miss (Titik Ujung)", hitmiss),
        ("Thickening", thickening),
        ("Pruning", pruning),
    ]

    for index, (title, result) in enumerate(items[1:], start=1):
        filename = f"branches_{index:02d}_{title.lower().replace(' ', '_')}.png"
        save_image(filename, result)

    return items


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    portrait = read_image(PORTRAIT_PATH)
    branches = read_image(BRANCHES_PATH)

    portrait_items = process_portrait(portrait)
    branches_items = process_branches(branches)

    portrait_montage = RESULT_DIR / "HASIL_PORTRAIT_MORFOLOGI.png"
    branches_montage = RESULT_DIR / "HASIL_BRANCHES_SKELETON.png"
    make_montage(portrait_items, portrait_montage)
    make_montage(branches_items, branches_montage)

    individual_images = list(RESULT_DIR.glob("*.png"))
    print("\n" + "=" * 55)
    print("SEMUA PROSES SELESAI!")
    print(f"Panel portrait: {len(portrait_items)}")
    print(f"Panel objek bercabang: {len(branches_items)}")
    print(f"Jumlah file PNG di folder results: {len(individual_images)}")
    print(f"Folder hasil: {RESULT_DIR}")
    print(f"Montage portrait: {portrait_montage}")
    print(f"Montage objek bercabang: {branches_montage}")
    print("=" * 55)


if __name__ == "__main__":
    try:
        main()
    except cv2.error as error:
        print("\nTerjadi kesalahan pada OpenCV:")
        print(error)
        raise
