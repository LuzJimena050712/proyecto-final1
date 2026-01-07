import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from django.shortcuts import render, redirect
from django.core.files.storage import FileSystemStorage
from django.http import HttpResponse
from io import BytesIO
import base64
import arff
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
import zipfile
import pickle


# ============================================
# FUNCIONES AUXILIARES
# ============================================

def load_kdd_dataset(data_path):
    """Lectura del DataSet NSL-KDD"""
    with open(data_path, 'r') as train_set:
        dataset = arff.load(train_set)
        attributes = [attr[0] for attr in dataset["attributes"]]
        return pd.DataFrame(dataset["data"], columns=attributes)


def train_val_test_split(df, rstate=42, shuffle=True, stratify=None):
    """División del dataset en train, validation y test"""
    strat = df[stratify] if stratify else None
    train_set, test_set = train_test_split(
        df, test_size=0.4, random_state=rstate, shuffle=shuffle, stratify=strat)
    strat = test_set[stratify] if stratify else None
    val_set, test_set = train_test_split(
        test_set, test_size=0.5, random_state=rstate, shuffle=shuffle, stratify=strat)
    return (train_set, val_set, test_set)


def crear_grafica_base64(figura):
    """Convierte una figura de matplotlib a base64"""
    buf = BytesIO()
    figura.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    plt.close(figura)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


# ============================================
# TRANSFORMADORES PERSONALIZADOS
# ============================================

class DataFrameSelector(BaseEstimator, TransformerMixin):
    """Selecciona columnas específicas del DataFrame"""
    def __init__(self, attribute_names):
        self.attribute_names = attribute_names
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        return X[self.attribute_names].values


class MostFrequentImputer(BaseEstimator, TransformerMixin):
    """Imputa valores faltantes con el valor más frecuente"""
    def fit(self, X, y=None):
        self.most_frequent_ = pd.Series([pd.Series(X[:, i]).value_counts().index[0] 
                                        for i in range(X.shape[1])])
        return self
    
    def transform(self, X, y=None):
        return pd.DataFrame(X).fillna(self.most_frequent_).values


# ============================================
# VISTA PRINCIPAL
# ============================================

def home(request):
    """Vista principal que maneja todo el flujo del proyecto"""
    context = {
        'paso_actual': request.session.get('paso_actual', 1),
    }
    
    # === PASO 1: SUBIR Y VISUALIZAR ARCHIVO ===
    if request.method == 'POST' and request.FILES.get('file'):
        uploaded_file = request.FILES['file']
        fs = FileSystemStorage(location='datasets/')
        
        # Crear directorio si no existe
        os.makedirs('datasets', exist_ok=True)
        
        file_path = fs.save(uploaded_file.name, uploaded_file)
        full_path = os.path.join('datasets', file_path)

        try:
            # Limpieza del archivo ARFF
            with open(full_path, 'r') as f:
                content = f.read()
                content = content.replace("'{", "{").replace("}'", "}").replace("'", "")
            
            temp_path = full_path + "_clean.arff"
            with open(temp_path, 'w') as temp:
                temp.write(content)

            # Guardar rutas en sesión
            request.session['dataset_path'] = temp_path
            request.session['paso_actual'] = 1
            
            # Cargar dataset
            df = load_kdd_dataset(temp_path)
            
            # Información básica del dataset
            context.update({
                'mensaje': f"✓ Archivo {uploaded_file.name} cargado correctamente.",
                'df_html': df.head(100).to_html(classes='table table-striped', index=False),
                'df_info': {
                    'filas': len(df),
                    'columnas': len(df.columns),
                    'nulos': df.isnull().sum().sum(),
                },
                'paso_actual': 1
            })

        except Exception as e:
            context['mensaje'] = f"✗ Error al leer el archivo: {e}"

    # === PASO 2: ANÁLISIS Y VISUALIZACIÓN ===
    elif 'analizar' in request.POST:
        full_path = request.session.get('dataset_path')
        if full_path and os.path.exists(full_path):
            df = load_kdd_dataset(full_path)
            
            # Generar visualizaciones
            graficas = []
            
            # Gráfica 1: Distribución de clases
            fig, ax = plt.subplots(figsize=(10, 6))
            df['class'].value_counts().plot(kind='bar', ax=ax, color='#2563eb')
            ax.set_title('Distribución de Clases', fontsize=14, fontweight='bold')
            ax.set_xlabel('Clase')
            ax.set_ylabel('Cantidad')
            plt.tight_layout()
            graficas.append(crear_grafica_base64(fig))
            
            # Gráfica 2: Protocol Type
            if 'protocol_type' in df.columns:
                fig, ax = plt.subplots(figsize=(10, 6))
                df['protocol_type'].value_counts().plot(kind='bar', ax=ax, color='#2563eb')
                ax.set_title('Distribución de Protocol Type', fontsize=14, fontweight='bold')
                ax.set_xlabel('Protocol Type')
                ax.set_ylabel('Cantidad')
                plt.tight_layout()
                graficas.append(crear_grafica_base64(fig))
            
            # Análisis de valores nulos
            nulos_info = []
            for col in df.columns:
                nulos = df[col].isnull().sum()
                if nulos > 0:
                    nulos_info.append({
                        'columna': col,
                        'nulos': nulos,
                        'porcentaje': f"{(nulos / len(df) * 100):.2f}%"
                    })
            
            request.session['paso_actual'] = 2
            context.update({
                'mensaje': "✓ Análisis completado.",
                'graficas': graficas,
                'nulos_info': nulos_info,
                'paso_actual': 2
            })
        else:
            context['mensaje'] = "✗ No hay archivo cargado."
    
    # === PASO 3: DIVISIÓN DEL DATASET ===
    elif 'particionar' in request.POST:
        full_path = request.session.get('dataset_path')
        if full_path and os.path.exists(full_path):
            df = load_kdd_dataset(full_path)

            # Partición del dataset
            train_set, val_set, test_set = train_val_test_split(
                df, stratify='protocol_type' if 'protocol_type' in df.columns else None
            )

            # Crear directorio datasets si no existe
            os.makedirs('datasets', exist_ok=True)

            # Guardar CSVs
            train_path = 'datasets/train_set.csv'
            val_path = 'datasets/val_set.csv'
            test_path = 'datasets/test_set.csv'

            train_set.to_csv(train_path, index=False)
            val_set.to_csv(val_path, index=False)
            test_set.to_csv(test_path, index=False)

            # Guardar rutas en sesión
            request.session['train_path'] = train_path
            request.session['val_path'] = val_path
            request.session['test_path'] = test_path

            # Crear gráficas de distribución
            img_list = []
            datasets_info = [
                ('Original', df, '#2563eb'),
                ('Training', train_set, '#1e40af'),
                ('Validation', val_set, '#3b82f6'),
                ('Test', test_set, '#60a5fa')
            ]

            for title, data, color in datasets_info:
                if 'protocol_type' in data.columns:
                    fig, ax = plt.subplots(figsize=(8, 6))
                    counts = data['protocol_type'].value_counts()
                    counts.plot(kind='bar', ax=ax, color=color)
                    ax.set_title(f'{title} - Protocol Type', fontsize=14, fontweight='bold')
                    ax.set_xlabel('Protocol Type', fontsize=12)
                    ax.set_ylabel('Cantidad', fontsize=12)
                    ax.grid(axis='y', alpha=0.3)
                    plt.tight_layout()
                    img_list.append(crear_grafica_base64(fig))

            # Estadísticas
            total = len(df)
            estadisticas = {
                'total': f"{total:,}",
                'train': f"{len(train_set):,}",
                'train_pct': "60%",
                'val': f"{len(val_set):,}",
                'val_pct': "20%",
                'test': f"{len(test_set):,}",
                'test_pct': "20%"
            }

            request.session['paso_actual'] = 3
            context.update({
                'mensaje': "✓ Partición completada exitosamente.",
                'graficas': img_list,
                'estadisticas': estadisticas,
                'paso_actual': 3
            })
        else:
            context['mensaje'] = "✗ No hay archivo cargado."

    # === PASO 4: PREPARACIÓN Y LIMPIEZA ===
    elif 'preparar' in request.POST:
        train_path = request.session.get('train_path')
        if train_path and os.path.exists(train_path):
            # Cargar datasets
            train_set = pd.read_csv(train_path)
            val_set = pd.read_csv(request.session.get('val_path'))
            test_set = pd.read_csv(request.session.get('test_path'))

            # Separar características y etiquetas
            X_train = train_set.drop('class', axis=1)
            y_train = train_set['class'].copy()
            X_val = val_set.drop('class', axis=1)
            y_val = val_set['class'].copy()
            X_test = test_set.drop('class', axis=1)
            y_test = test_set['class'].copy()

            # Identificar columnas numéricas y categóricas
            num_attribs = X_train.select_dtypes(include=[np.number]).columns.tolist()
            cat_attribs = X_train.select_dtypes(include=['object']).columns.tolist()

            # Pipeline de preparación
            num_pipeline = Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', RobustScaler())
            ])

            cat_pipeline = Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
            ])

            # Transformador completo
            full_pipeline = ColumnTransformer([
                ('num', num_pipeline, num_attribs),
                ('cat', cat_pipeline, cat_attribs)
            ])

            # Aplicar transformaciones
            X_train_prepared = full_pipeline.fit_transform(X_train)
            X_val_prepared = full_pipeline.transform(X_val)
            X_test_prepared = full_pipeline.transform(X_test)

            # Guardar datos preparados y pipeline
            prepared_dir = 'datasets/prepared'
            os.makedirs(prepared_dir, exist_ok=True)

            np.save(f'{prepared_dir}/X_train_prepared.npy', X_train_prepared)
            np.save(f'{prepared_dir}/X_val_prepared.npy', X_val_prepared)
            np.save(f'{prepared_dir}/X_test_prepared.npy', X_test_prepared)
            y_train.to_csv(f'{prepared_dir}/y_train.csv', index=False)
            y_val.to_csv(f'{prepared_dir}/y_val.csv', index=False)
            y_test.to_csv(f'{prepared_dir}/y_test.csv', index=False)

            # Guardar pipeline
            with open(f'{prepared_dir}/pipeline.pkl', 'wb') as f:
                pickle.dump(full_pipeline, f)

            # Información de la preparación
            info_preparacion = {
                'num_features': len(num_attribs),
                'cat_features': len(cat_attribs),
                'total_features': X_train_prepared.shape[1],
                'num_attribs': num_attribs[:10],  # Mostrar solo 10
                'cat_attribs': cat_attribs
            }

            request.session['paso_actual'] = 4
            request.session['prepared_dir'] = prepared_dir
            context.update({
                'mensaje': "✓ Datos preparados y transformados correctamente.",
                'info_preparacion': info_preparacion,
                'paso_actual': 4
            })
        else:
            context['mensaje'] = "✗ Primero debes particionar el dataset."

    # === PASO 5: RESUMEN Y ESTADÍSTICAS FINALES ===
    elif 'resumen' in request.POST:
        prepared_dir = request.session.get('prepared_dir')
        if prepared_dir and os.path.exists(prepared_dir):
            # Cargar datos
            X_train = np.load(f'{prepared_dir}/X_train_prepared.npy', allow_pickle=True)
            X_val = np.load(f'{prepared_dir}/X_val_prepared.npy', allow_pickle=True)
            X_test = np.load(f'{prepared_dir}/X_test_prepared.npy', allow_pickle=True)
            y_train = pd.read_csv(f'{prepared_dir}/y_train.csv')
            y_val = pd.read_csv(f'{prepared_dir}/y_val.csv')
            y_test = pd.read_csv(f'{prepared_dir}/y_test.csv')

            # Generar gráficas de resumen
            graficas = []

            # Distribución de clases en cada conjunto
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            for idx, (y_data, title) in enumerate([(y_train, 'Training'), 
                                                     (y_val, 'Validation'), 
                                                     (y_test, 'Test')]):
                y_data['class'].value_counts().plot(kind='bar', ax=axes[idx], color='#2563eb')
                axes[idx].set_title(f'{title} Set - Distribución de Clases', fontweight='bold')
                axes[idx].set_xlabel('Clase')
                axes[idx].set_ylabel('Cantidad')
                axes[idx].grid(axis='y', alpha=0.3)
            
            plt.tight_layout()
            graficas.append(crear_grafica_base64(fig))

            # Gráfica de tamaños de conjuntos
            fig, ax = plt.subplots(figsize=(10, 6))
            sizes = [len(X_train), len(X_val), len(X_test)]
            labels = ['Training', 'Validation', 'Test']
            colors = ['#2563eb', '#1e40af', '#3b82f6']
            ax.bar(labels, sizes, color=colors)
            ax.set_title('Tamaño de cada conjunto de datos', fontweight='bold')
            ax.set_ylabel('Número de muestras')
            ax.grid(axis='y', alpha=0.3)
            
            # Agregar valores en las barras
            for i, (label, size) in enumerate(zip(labels, sizes)):
                ax.text(i, size + max(sizes)*0.02, f'{size:,}', 
                       ha='center', va='bottom', fontweight='bold')
            
            plt.tight_layout()
            graficas.append(crear_grafica_base64(fig))

            resumen = {
                'train_shape': X_train.shape,
                'val_shape': X_val.shape,
                'test_shape': X_test.shape,
                'train_class_dist': y_train['class'].value_counts().to_dict(),
                'val_class_dist': y_val['class'].value_counts().to_dict(),
                'test_class_dist': y_test['class'].value_counts().to_dict(),
            }

            request.session['paso_actual'] = 5
            context.update({
                'mensaje': "✓ Proceso completado. Datos listos para entrenamiento.",
                'graficas': graficas,
                'resumen': resumen,
                'paso_actual': 5
            })
        else:
            context['mensaje'] = "✗ Primero debes preparar los datos."

    return render(request, 'datasets/mostrar_dataset.html', context)


def descargar_zip(request):
    """Descarga los archivos CSV en un ZIP"""
    file_paths = {
        'train_set.csv': 'datasets/train_set.csv',
        'validation_set.csv': 'datasets/val_set.csv',
        'test_set.csv': 'datasets/test_set.csv'
    }
    
    # Verificar que existan los archivos
    for path in file_paths.values():
        if not os.path.exists(path):
            return HttpResponse(
                "Los archivos aún no han sido generados. Particiona el dataset primero.", 
                status=404
            )
    
    # Crear ZIP en memoria
    zip_buffer = BytesIO()
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        for filename, filepath in file_paths.items():
            zip_file.write(filepath, filename)
    
    # Preparar respuesta
    zip_buffer.seek(0)
    response = HttpResponse(zip_buffer.read(), content_type='application/zip')
    response['Content-Disposition'] = 'attachment; filename="datasets_particionados.zip"'
    return response


def descargar_preparados(request):
    """Descarga los archivos preparados en un ZIP"""
    prepared_dir = request.session.get('prepared_dir', 'datasets/prepared')
    
    if not os.path.exists(prepared_dir):
        return HttpResponse(
            "Los archivos preparados no existen. Completa la preparación primero.",
            status=404
        )
    
    # Crear ZIP en memoria
    zip_buffer = BytesIO()
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        for filename in os.listdir(prepared_dir):
            filepath = os.path.join(prepared_dir, filename)
            if os.path.isfile(filepath):
                zip_file.write(filepath, filename)
    
    # Preparar respuesta
    zip_buffer.seek(0)
    response = HttpResponse(zip_buffer.read(), content_type='application/zip')
    response['Content-Disposition'] = 'attachment; filename="datasets_preparados.zip"'
    return response


def reset(request):
    """Reinicia el proceso"""
    # Limpiar sesión
    for key in list(request.session.keys()):
        del request.session[key]
    
    return redirect('home')
