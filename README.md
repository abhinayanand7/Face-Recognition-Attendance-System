Face Recognition Attendance System


📌 Overview

The Face Recognition Attendance System is an automated solution designed to simplify and modernize the process of recording student attendance. It replaces traditional manual methods with a smart system that uses facial recognition technology to ensure accuracy and prevent proxy attendance.


🚀 Features

🎥 Real-time attendance using live webcam

🧠 Face detection and recognition using AI

❌ Eliminates proxy attendance

📊 Stores attendance records efficiently (CSV format)

⚡ Fast and accurate processing

🖥️ Easy to use interface


🛠️ Tech Stack

Programming Language: Python

Libraries & Tools:

OpenCV (for video processing)

dlib (for face recognition)

NumPy

Pandas

Hardware: Webcam / Camera


⚙️ How It Works

The system captures live video through a webcam.

Video is converted into frames using OpenCV.

Faces are detected in each frame.

Detected faces are recognized using a trained model (dlib).

Recognized faces are matched with stored images in the database.

Attendance is automatically marked and stored in a CSV file.


📂 Project Structure
Face-Recognition-Attendance-System/
│── dataset/              # Stored images of students  
│── trainer/              # Trained model files  
│── attendance/           # Attendance records (CSV)  
│── main.py               # Main execution file  
│── requirements.txt      # Dependencies  


📊 Advantages

Saves time and reduces manual effort

Prevents fake or proxy attendance

High accuracy with proper training

Scalable for schools and colleges


🔮 Future Enhancements

Integration with cloud database

Mobile app support

Mask detection support

Real-time dashboard for analytics

📖 Reference

Research Paper: https://ieeexplore.ieee.org/document/9215441

