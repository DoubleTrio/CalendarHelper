export const acceptedImages = ["image/png", "image/jpeg", "image/webp"];

/** @param {File} file @returns {Promise<string>} */
export function readImage(file) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = () => reject(new Error("Could not read the image."));
        reader.readAsDataURL(file);
    });
}
