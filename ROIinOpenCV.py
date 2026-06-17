import cv2
import numpy as np
from keras.models import load_model
from skimage.transform import resize, pyramid_reduce
import PIL
from PIL import Image

model = load_model('CNNmodel.h5')

# Define skin color ranges in HSV
LOWER_BROWN = np.array([0, 50, 50])
UPPER_BROWN = np.array([20, 150, 255])


def prediction(pred):
    return(chr(pred+ 65))


def keras_predict(model, image):
    data = np.asarray( image, dtype="int32" )
    
    pred_probab = model.predict(data)[0]
    pred_class = list(pred_probab).index(max(pred_probab))
    return max(pred_probab), pred_class

def keras_process_image(img):
    
    image_x = 28
    image_y = 28
    img = cv2.resize(img, (1,28,28), interpolation = cv2.INTER_AREA)
  
    return img
 

def crop_image(image, x, y, width, height):
    return image[y:y + height, x:x + width]

def find_hand_contours(hsv):
    """
    Find hand contours in the frame using skin color segmentation.
    Returns the ROI containing the hand if found, None otherwise.
    """
    # Create mask for skin color
    mask = cv2.inRange(hsv, LOWER_BROWN, UPPER_BROWN)
    
    # Apply Gaussian blur to reduce noise
    blurred_mask = cv2.GaussianBlur(mask, (5, 5), 0)
    
    # Find contours
    contours, _ = cv2.findContours(blurred_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # If no contours found, return None
    if not contours:
        return None
    
    # Find the largest contour (hand)
    largest_contour = max(contours, key=cv2.contourArea)
    
    # Check if contour is of reasonable size (hand-sized)
    area = cv2.contourArea(largest_contour)
    if area < 5000:  # Minimum hand size threshold
        return None
    
    # Get bounding box and return ROI
    x, y, w, h = cv2.boundingRect(largest_contour)
    
    # Ensure bounding box is within image bounds
    x = max(0, min(x, hsv.shape[1] - w))
    y = max(0, min(y, hsv.shape[0] - h))
    
    return image[y:y + h, x:x + w]


def main():
    l = []
    
    cam_capture = cv2.VideoCapture(0)
    
    while True:
        _, image_frame = cam_capture.read()
        hsv = cv2.cvtColor(image_frame, cv2.COLOR_BGR2HSV)
        
        # Find hand ROI
        hand_roi = find_hand_contours(hsv)
        
        if hand_roi is None:
            # No hand detected, display message
            cv2.putText(image_frame, "No hand detected", (100, 300), 
                       cv2.FONT_HERSHEY_COMPLEX, 2.0, (0, 255, 0), 3)
            print("No hand detected in frame.")
        else:
            # Process the hand ROI
            im2 = hand_roi
            if im2 is not None:
                image_grayscale = cv2.cvtColor(im2, cv2.COLOR_BGR2GRAY)
                
                image_grayscale_blurred = cv2.GaussianBlur(image_grayscale, (15, 15), 0)
                im3 = cv2.resize(image_grayscale_blurred, (28, 28), interpolation=cv2.INTER_AREA)
                im4 = np.resize(im3, (28, 28, 1))
                im5 = np.expand_dims(im4, axis=0)
                
                pred_probab, pred_class = keras_predict(model, im5)
                curr = prediction(pred_class)
                
                cv2.putText(image_frame, curr, (700, 300), cv2.FONT_HERSHEY_COMPLEX, 2.0, (255, 255, 255), lineType=cv2.LINE_AA)
                
                if im2.shape[1] >= 600:
                    cv2.rectangle(im2, (300 - im2.shape[1]//2, 300 - im2.shape[0]//2), 
                                 (300 + im2.shape[1]//2, 300 + im2.shape[0]//2), (255, 255, 00), 3)
                    cv2.imshow("Cropped Hand", im2)
            else:
                cv2.putText(image_frame, "Detection failed", (100, 300), 
                           cv2.FONT_HERSHEY_COMPLEX, 2.0, (0, 0, 255), 3)
        
        # Display frame
        cv2.rectangle(image_frame, (300, 300), (600, 600), (255, 255, 00), 3)
        cv2.imshow("frame", image_frame)
        
        if cv2.waitKey(25) & 0xFF == ord('q'):
            cv2.destroyAllWindows()
            break
        elif cv2.waitKey(25) & 0xFF == ord('k'):
            cv2.destroyAllWindows()
            break


if __name__ == '__main__':
    main()

cam_capture.release()
if 'image_frame' in locals() and image_frame is not None:
    cv2.destroyAllWindows()
