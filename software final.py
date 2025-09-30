import os
import re
import nltk
import pandas as pd
import matplotlib.pyplot as plt

from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from PyPDF2 import PdfReader
from tkinter import Tk, filedialog
from nltk.util import ngrams
from wordcloud import WordCloud  # type: ignore
from sklearn.feature_extraction.text import CountVectorizer

# Baixa os recursos necessários do NLTK
nltk.download('punkt')
nltk.download('stopwords')

# Define stopwords em inglês
stop_words = set(stopwords.words('english'))

# Palavras-chave das categorias temáticas
finances_keywords = [
    'developmentism', 'taxes', 'exchange', 'external investments',
    'fees', 'interest', 'interest rate', 'interest rates', 'dollar price',
    'finance', 'inflation', 'trade balance', 'fiscal balance', 'deficits',
    'fiscal account', 'macroeconomics', 'macroeconomic prices', 'fiscal policy',
    'foreign indebtedness policy', 'surplus', 'import tariffs', 'monetary policies', 'IMF',
    'WTO', 'institutions', 'trading', 'trade', 'creation', 'create', 'macroeconomic',
    # 'exchange rate' intentionally omitted to avoid overlap with 'competitive exchange rate'
]

industrialization_keywords = [
    'development', 'competitive industries', 'education', 'infrastructure',
    'public health', 'salaries', 'productivity', 'market',
    'wage rate', 'profit rate', 'multilateral system', 'inclusive growth',
    'economic cooperation', 'emerging markets', 'job creation', 'economic globalization',
    'bretton woods', 'bwi', 'imf', 'international monetary fund', 'development finance institution',
    'poverty and inequality', 'developing countries', 'least developed countries',
    'increase representation', 'equitable representation', 'protectionist measures',
    'industrial'
]

institutional_keywords = [
    'governance', 'multilateralism', 'united nations', 'global south',
    'cooperation', 'reform', 'institutional reform', 'global governance',
    'decision-making', 'leadership', 'global institutions', 'un', 'g20',
    'security council', 'development bank', 'brics bank'
]

# Palavras-chave do Novo Desenvolvimentismo (ND)
nd_keywords = [
    'competitive exchange rate',  # More specific than 'exchange rate'
    'industrial policy', 'fiscal responsibility',
    'developmental state', 'productive sophistication', 'structural change',
    'current account equilibrium', 'public investment', 'macroeconomic policy',
    'exchange rate policy', 
    'interest rate',  # 'interest rate' is intentionally present in both nd_keywords and finances_keywords because it is a key concept in both general macroeconomic/financial discussions and in the specific context of Novo Desenvolvimentismo (ND) policy analysis.
    'inflation targeting', 'trade balance',
    'exchange rate overvaluation', 'capital controls', 'effective demand',
    'external constraint', 'growth with stability', 'innovation policy', 'wage-led growth',
    'developmental macroeconomics', 'structural transformation', 
    'state intervention', 'developmental economics', 'economic sovereignty', 'South-South cooperation',
    'sustainable development', 'inclusive development', 'productive development', 'economic diversification', 'social inclusion',
    'economic stability', 'economic growth', 'developmental strategies', 'economic resilience', 'structural reforms', 'developmental policies',
    

]


# Palavras-chave que indicam possível divergência com ND
nd_divergent_keywords = [
    'market fundamentalism', 'full liberalization', 'floating exchange rate',
    'austerity measures', 'structural adjustment', 'privatization wave',
    'neoliberal reforms', 'fiscal austerity', 'minimal state', 'complete deregulation'
]

def clean_text(text):
    """
    Limpa o texto removendo caracteres especiais e normalizando espaços.
    """
    text = text.replace('\xa0', ' ')
    text = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', text)
    text = re.sub(r'-\s+', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def clean_sentence(sentence):
    """
    Limpa uma sentença, normalizando espaços.
    """
    sentence = re.sub(r'\s+', ' ', sentence)
    return sentence.strip()

def extract_text_from_pdf(pdf_path):
    """
    Extrai e limpa o texto de um arquivo PDF.
    """
    reader = PdfReader(pdf_path)
    raw_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            raw_text += text + " "
    return clean_text(raw_text)

def get_doc_name_from_filename(filename):
    """
    Retorna o nome do documento a partir do nome do arquivo, removendo prefixos e extensão.
    """
    base = os.path.basename(filename)
    return (base[7:] if len(base) >= 7 else base).replace('.pdf', '')

def verificar_congruencia(sentence, nd_keywords, nd_divergent_keywords):
    """
    Classifica frase como 'Congruente', 'Divergente' ou 'Neutra' em relação ao Novo Desenvolvimentismo.
    """
    s = sentence.lower()
    for term in nd_keywords:
        if term in s:
            return 'Congruente'
    for term in nd_divergent_keywords:
        if term in s:
            return 'Divergente'
    return 'Neutra'

def process_text(text, doc_name):
    """
    Processa o texto extraído: tokeniza em sentenças e palavras, filtra stopwords,
    gera n-gramas, identifica palavras-chave e categorias, e avalia congruência ND.
    """
    data = []
    sentences = sent_tokenize(text)

    for sentence in sentences:
        words = word_tokenize(sentence.lower())
        filtered_words = [w for w in words if w.isalpha() and w not in stop_words]

        # Gera bigramas e trigramas a partir das palavras filtradas
        ngram_sequence = filtered_words + [
            ' '.join(bg) for bg in ngrams(filtered_words, 2)
        ] + [
            ' '.join(tg) for tg in ngrams(filtered_words, 3)
        ]

        matched_keywords = []
        matched_categories = []

        # Identifica se algum termo corresponde às palavras-chave de cada categoria
        for term in ngram_sequence:
            if term in finances_keywords:
                matched_keywords.append(term)
                matched_categories.append('Finances')
            elif term in industrialization_keywords:
                matched_keywords.append(term)
                matched_categories.append('Industrialization')
            elif term in institutional_keywords:
                matched_keywords.append(term)
                matched_categories.append('Institutional')

        # Se encontrou palavras-chave, adiciona entrada à lista de resultados
        if matched_keywords:
            congruencia_nd = verificar_congruencia(sentence, nd_keywords, nd_divergent_keywords)
            data.append({
                'Document': doc_name,
                'Category': ', '.join(sorted(set(matched_categories))),
                'Keyword': ', '.join(sorted(set(matched_keywords), key=matched_keywords.index)),
                'Related Words in Sentence': ', '.join(filtered_words),
                'Context Sentence': clean_sentence(sentence),
                'Congruência ND': congruencia_nd
            })
    return data

def save_unique_csv(df, base_name="brics_analysis_detalhada", max_versions=10):
    """
    Salva o DataFrame em um arquivo CSV, evitando sobrescrever arquivos existentes.
    Cria versões numeradas até o máximo especificado.
    """
    for i in range(1, max_versions + 1):
        filename = f"{base_name}_{i}.csv"
        if not os.path.exists(filename):
            df.to_csv(filename, index=False)
            print(f"\n✅ Arquivo salvo como: {filename}")
            return
    print("⚠️ Limite de versões excedido. Nenhum arquivo salvo.")

def print_summary(df):
    """
    Imprime um resumo estatístico dos dados processados, incluindo:
    - Número de documentos analisados
    - Frases únicas processadas
    - Ocorrências totais de palavras-chave
    - Ocorrências por categoria
    - Palavras-chave mais frequentes
    """
    print("\n📊 RESUMO ESTATÍSTICO:")
    print(f"- Documentos analisados: {df['Document'].nunique()}")
    print(f"- Frases únicas processadas: {df['Context Sentence'].nunique()}")
    print(f"- Ocorrências totais de palavras-chave: {df.shape[0]}")

    print("\n📁 Ocorrências por categoria:")
    print(df['Category'].value_counts())

    print("\n🔠 Palavras-chave mais frequentes:")
    print(df['Keyword'].value_counts().head(10))

def gerar_nuvens_por_categoria(df):
    """
    Gera e salva nuvens de palavras para cada categoria, com base nas palavras-chave encontradas.
    """
    for cat in df['Category'].unique():
        texto = ' '.join(df[df['Category'] == cat]['Keyword']).lower()
        if texto.strip():
            wordcloud = WordCloud(width=800, height=400, background_color='white', colormap='viridis').generate(texto)
            filename = f"wordcloud_{cat.replace(' ', '_').lower()}.png"
            wordcloud.to_file(filename)
            print(f"✅ Nuvem de palavras salva como: {filename}")

def plot_keywords_bar(df):
    """
    Gera e exibe um gráfico de barras com as 15 palavras-chave mais frequentes.
    Salva o gráfico em um arquivo PNG.
    """
    plt.figure(figsize=(12, 6))
    top_keywords = df['Keyword'].value_counts().head(15)
    top_keywords.plot(kind='bar', color='skyblue')
    plt.title("Top 15 Palavras-chave (ordem preservada)")
    plt.xlabel("Palavras-chave")
    plt.ylabel("Frequência")
    plt.tight_layout()
    plt.savefig("frequencia_keywords_ordenada.png")
    plt.show()

def plot_keywords_by_document(df):
    """
    Gera um gráfico de barras empilhadas mostrando a frequência de termos por categoria em cada documento.
    Salva o gráfico em um arquivo PNG.
    """
    doc_keyword_counts = df.groupby(['Document', 'Category']).size().unstack(fill_value=0)
    doc_keyword_counts.plot(kind='bar', stacked=True, figsize=(12, 6), colormap='tab10')
    plt.title('Ocorrência de Categorias por Documento')
    plt.xlabel('Documento')
    plt.ylabel('Frequência de Termos')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig("categorias_por_documento.png")
    plt.show()

def print_congruence_report(df):
    """
    Gera e imprime resumo da congruência ND: totais, percentuais e gráficos.
    """
    print("\n📑 RELATÓRIO DE CONGRUÊNCIA ND:")

    total = df.shape[0]
    congr_counts = df['Congruência ND'].value_counts()
    for label in ['Congruente', 'Divergente', 'Neutra']:
        count = congr_counts.get(label, 0)
        pct = (count / total * 100) if total else 0
        print(f"- {label}: {count} ({pct:.1f}%)")

    # Gráfico de pizza
    plt.figure(figsize=(6, 6))
    congr_counts.plot.pie(autopct='%1.1f%%', colors=['#6fb96f', '#e57373', '#fbc02d'])
    plt.title("Distribuição de Congruência ND nas Declarações")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig("congruencia_nd_pizza.png")
    plt.show()

    # Gráfico de barras por documento
    plt.figure(figsize=(10, 6))
    doc_cong = df.groupby(['Document', 'Congruência ND']).size().unstack(fill_value=0)
    doc_cong.plot(kind='bar', stacked=True, colormap='Accent', ax=plt.gca())
    plt.title('Congruência ND por Documento')
    plt.xlabel('Documento')
    plt.ylabel('Número de Frases')
    plt.tight_layout()
    plt.savefig("congruencia_nd_por_documento.png")
    plt.show()

def analyze_documents():
    """
    Função principal:
    - Abre uma janela para seleção de arquivos PDF.
    - Extrai e processa o texto de cada PDF selecionado.
    - Salva os resultados em CSV, exibe resumo estatístico e gera gráficos.
    - Gera e imprime relatório de congruência ND.
    """
    root = Tk()
    root.withdraw()
    file_paths = filedialog.askopenfilenames(title="Selecione os PDFs", filetypes=[("PDF files", "*.pdf")])
    all_data = []
    for path in file_paths:
        doc_name = get_doc_name_from_filename(path)
        text = extract_text_from_pdf(path)
        processed_data = process_text(text, doc_name)
        all_data.extend(processed_data)
    df = pd.DataFrame(all_data)
    save_unique_csv(df)
    print_summary(df)
    gerar_nuvens_por_categoria(df)
    plot_keywords_bar(df)
    plot_keywords_by_document(df)
    print_congruence_report(df)

if __name__ == "__main__":
    analyze_documents()