from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('descargar-zip/', views.descargar_zip, name='descargar_zip'),
    path('descargar-preparados/', views.descargar_preparados, name='descargar_preparados'),
    path('reset/', views.reset, name='reset'),
]
