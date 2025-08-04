from django.urls import path
from . import views

urlpatterns = [
    path('', views.loginpage, name='login'),          # Login as default root
    path('login/', views.loginpage, name='login'),    # Explicit login URL
    path('register/', views.registerpage, name='register'),
    path('home/', views.home, name='home'),
    path('heart/', views.heart, name='heart'),
    path('disease/', views.disease, name='disease'),
    path('logout/', views.logoutpage, name='logout'),
]
