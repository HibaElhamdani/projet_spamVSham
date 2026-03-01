partie 3 : vectorisation 
Question 1 : Quelle méthode capture le mieux la sémantique ?

FASTTEXT capture le mieux la SÉMANTIQUE car :
    -Il apprend le SENS des mots (pas juste la fréquence)
    -Il utilise les sous-parties des mots tokinisation des mots 
    -Il gère les mots inconnus
    -MAIS : Sur petit dataset, il manque de données            
     pour bien apprendre le sens  

Question 2 : Pourquoi TF-IDF peut-il être plus performant que BoW ?

    PONDÉRATION PAR IMPORTANCE cad il donne importance un mot a un autre 
    MEILLEURE DISCRIMINATION 

Question 3 : Avantages et Limites des Embeddings sur Petit Dataset

    Avantage:
    Capture le SENS des mots  
    Pas d'overfitting théorique
    Gère la SIMILARITÉ

    LIMITES :
    BESOIN DE BEAUCOUP DE DONNÉES
    PERFORMANCE FAIBLE

Étude Comparative :
1 et 2 . Construire un tableau comparatif des performances.
    contient tableau comparatif est les 3 meilleur
    ![alt text](image.png)

3. 
    1. IMPACT DU NETTOYAGE 

    CE QU'ON A FAIT :                                          
    ─────────────────                                          
  - Suppression des URLs                                    
  - Suppression de la ponctuation                           
  - Suppression des caractères spéciaux                     
  - Conversion en minuscules                                
  - MAIS : Gardé l'information dans des features binaires

    Le nettoyage intelligent améliore significativement les performances.                                                                     
    Les features supplémentaires (has_url, has_chiffre, etc.) 
    sont très discriminantes pour détecter les spam. 

    2. IMPACT DU PRÉTRAITEMENT :
    TROIS MÉTHODES TESTÉES :
        1. Minimal : Tokenisation simple                          
        2. Stemming : Tokenisation + Stopwords + Stemming         
        3. Lemmatisation : Tokenisation + Stopwords + Lemma 

        Minimal        │ TF-IDF + Features │ 94.95%          
        Stemming       │ BoW + Features    │ 95.13%          
        Lemmatisation  │ BoW + Features    │ 95.15% 

                                                                  
    Les 3 prétraitements donnent des résultats très proches.  
    Lemmatisation est légèrement meilleure car :              
    - Réduit les mots à leur forme de base (dictionnaire) 

    3. Impact de la Vectorisation

    QUATRE MÉTHODES TESTÉES :                                  
  ──────────────────────────                                 
     1. BoW (Bag of Words)                                     
     2. TF-IDF                                                 
     3. Word2Vec                                               
     4. FastText 

     BoW et TF-IDF sont TRÈS supérieurs aux embeddings car :  
  - Dataset petit (5569 messages)                           
  - Textes courts (SMS = 4-10 mots)                        
  - Embeddings ont besoin de millions de données           
  - BoW/TF-IDF fonctionnent bien sur petits datasets 

   4. Impact du Modèle

    MODÈLE UTILISÉ : Logistic Regression           

    PARAMÈTRES OPTIMISÉS PAR GRIDSEARCH :                     
  ──────────────────────────────────────                     
  - C (régularisation)   

  La régularisation (C) a un impact important :             
  - C trop élevé → Overfitting (modèle trop complexe)       
  - C trop faible → Underfitting (modèle trop simple)       
  - C = 0.5 → Bon équilibre (meilleur résultat) 


Questions de réflexion :

1. Pourquoi les embeddings peuvent être moins performants sur un petit dataset ?

     Manque de contexte :                                   
     Les embeddings apprennent le sens en regardant les     
     mots autour. Avec peu de données, ils ne voient pas   
     assez de contextes différents pour bien apprendre

    Textes trop courts :                                   
     Les SMS ont 4-10 mots en moyenne. Pas assez de mots   
     autour pour créer un contexte riche 

    Besoin de millions de données :                        
     Word2Vec/FastText nécessitent des millions de documents

     
2. Quelle est la complexité computationnelle de chaque méthode ? (temps memoire etc)

    1. BOW - COMPLEXITÉ FAIBLE : car il compte combien de fois le mot apparait 
      Temps : O(n × m)                                          
      - n = nombre de documents                                 
      - m = nombre de mots par document 
    Mémoire : Matrice sparse (peu de mémoire)

    2. TF-IDF - COMPLEXITÉ FAIBLE
         Temps : O(n × m) + O(V)                                   
    - n = nombre de documents                                 
    - m = nombre de mots par document                         
    - V = taille du vocabulaire 
    Mémoire : Matrice sparse (peu de mémoire) 

    3. WORD2VEC - COMPLEXITÉ ÉLEVÉE

     Ce qu'il fait :                                            
  - Crée un réseau de neurones                              
  - Entraîne sur TOUTES les paires de mots                  
  - Plusieurs itérations (epochs)                           
  - Calcule des vecteurs pour chaque mot                    
                                                             
  Temps : O(n × m × d × e)                                  
  - n = nombre de documents                                 
  - m = nombre de mots par document                         
  - d = dimension des vecteurs (100)                        
  - e = nombre d'epochs 

  mémoire : Matrice dense (plus de mémoire)

  4. FASTTEXT - COMPLEXITÉ TRÈS ÉLEVÉE

    Temps : O(n × m × s × d × e)                              
  - s = nombre de sous-mots par mot (3-6x plus)            
                                                             
  Le plus lent de tous !                                    
                                                             
  Mémoire : Encore plus que Word2Vec 

3. Quel pipeline recommanderiez-vous pour un déploiement en production ?

  Minimal + TF-IDF + Features + Logistic Regression 

  car :
  MINIMAL :                                                  
  ──────────                                                 
  - Pas besoin de Stemmer                                   
  - Pas besoin de Lemmatizer                                
  - Pas besoin de télécharger WordNet                       
  - Moins de code = Moins de bugs 

  Dépendances :                                              
 - scikit-learn                                            
 - numpy                                                    
 - pandas                                                   
   → 3 packages, tous stables 

OVERFITTING :                                              
                                                             
  Minimal + TF-IDF : 0.70% ← LE PLUS BAS !                  
  Stemming + BoW   : 1.92%    

4. Comment améliorer ce système (n-grams, tuning, cross-validation, regularisation) ?

    1. Cross-Validation
        La cross-validation a été utilisée avec 5 folds (cv=5) dans le GridSearchCV. Cette technique divise les données d'entraînement en 5 parties. Le modèle est entraîné sur 4 parties et testé sur la 5ème, puis on répète 5 fois

    2. Régularisation
        La régularisation a été appliquée via le paramètre C de la Logistic Regression. Ce paramètre contrôle la complexité du modèle. Un C élevé (ex: 100) donne un modèle complexe qui risque l'overfitting. Un C faible (ex: 0.5) donne un modèle plus simple qui généralise mieux. Grâce au GridSearch, nous avons trouvé la valeur optimale de C qui réduit l'overfitting de 7% à moins de 2%.

    3. Tuning des Hyperparamètres
        Le tuning a été réalisé avec GridSearchCV en testant plusieurs combinaisons de paramètres : différentes valeurs de C, différents solvers (lbfgs, liblinear), et différentes options de class_weight (None, balanced). GridSearch teste automatiquement toutes les combinaisons et sélectionne la meilleure.

    4. Features Supplémentaires
       L'ajout de features supplémentaires (has_url, has_chiffre, has_special, has_majuscule, longueur_message) a permis une amélioration significative de +3-4% en F1-Score. Ces features capturent des informations importantes perdues lors du nettoyage du texte

    
    5. N-grams
       Les n-grams permettent de capturer des séquences de mots qui apparaissent ensemble. Un unigram considère chaque mot individuellement ("free", "money"). Un bigram capture les paires de mots ("free money"). Un trigram capture les triplets ("call now free"). Dans notre cas, utiliser ngram_range=(1,2) permet de détecter que "free money" ensemble est un indicateur fort de spam
    

