from django.shortcuts import render, redirect
from django.contrib.auth.models import User
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

from .model import predict_heart_disease 

# Load your DL model once
model = load_model("heart_disease_model.h5")

def registerpage(request):
    if request.method == 'POST':
        username = request.POST.get('username')
        password = request.POST.get('password')
        confpassword = request.POST.get('confpassword')
        if password != confpassword:
            return render(request, 'register.html', {'result': 'ERROR'})
        User.objects.create_user(username=username, password=password)
        return redirect('login')
    return render(request, 'register.html')

def loginpage(request):
    if request.user.is_authenticated:
        return redirect('home')

    if request.method == 'POST':
        username = request.POST.get('username')
        password = request.POST.get('password')
        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)
            return redirect('home')
        else:
            return render(request, 'login.html', {'result': 'Invalid credentials'})

    return render(request, 'login.html')

@login_required
def home(request):
    return render(request, 'home.html')

@login_required
def heart(request):
    prediction = None
    if request.method == 'POST':
        age = int(request.POST['age'])
        sex = int(request.POST['sex'])
        cp = int(request.POST['cp'])
        trestbps = int(request.POST['trestbps'])
        chol = int(request.POST['chol'])
        fbs = int(request.POST['fbs'])
        restecg = int(request.POST['restecg'])
        thalach = int(request.POST['thalach'])
        exang = int(request.POST['exang'])
        oldpeak = float(request.POST['oldpeak'])
        slope = int(request.POST['slope'])
        ca = int(request.POST['ca'])
        thal = int(request.POST['thal'])

        data = [[age, sex, cp, trestbps, chol, fbs, restecg,
                 thalach, exang, oldpeak, slope, ca, thal]]

        prediction = predict_heart_disease(data)

    return render(request, 'heart.html', {'prediction': prediction})

@login_required
def disease(request):
    result = ""
    if request.method == 'POST' and request.FILES.get('file'):
        img_file = request.FILES['file']

        # Ensure media folder exists
        media_folder = 'media'
        if not os.path.exists(media_folder):
            os.makedirs(media_folder)

        img_path = os.path.join(media_folder, img_file.name)

        # Save uploaded file
        with open(img_path, 'wb+') as destination:
            for chunk in img_file.chunks():
                destination.write(chunk)

        # Preprocess and predict
        img = image.load_img(img_path, target_size=(150, 150))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0

        prediction = model.predict(img_array)
        if prediction[0][0] >= 0.5:
            result = "Heart Disease Detected"
        else:
            result = "Normal"

    return render(request, 'disease.html', {'result': result})

def logoutpage(request):
    logout(request)
    return redirect('login')
