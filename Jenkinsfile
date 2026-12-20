pipeline {
    agent any

    environment {
        IMAGE = "ghcr.io/dorramani66-droid/hotel-cancellation-api"
    }

    triggers {
        // Declenche par le webhook GitHub a chaque push
        githubPush()
    }

    stages {
        stage('Installation') {
            steps {
                sh '''
                    python3 -m venv venv
                    . venv/bin/activate
                    pip install -r requirements-dev.txt
                '''
            }
        }

        stage('Entrainement') {
            steps {
                sh '. venv/bin/activate && python ci/entrainer_ci.py'
            }
        }

        stage('Tests') {
            steps {
                sh '. venv/bin/activate && pytest -v'
            }
        }

        stage('Image Docker') {
            steps {
                sh 'docker build -f docker/Dockerfile -t $IMAGE:latest -t $IMAGE:$GIT_COMMIT .'
            }
        }

        stage('Publication GHCR') {
            when { branch 'develop' }
            steps {
                // Le jeton est stocke dans Jenkins (identifiant github-pat), jamais dans le depot
                withCredentials([usernamePassword(credentialsId: 'github-pat',
                                                  usernameVariable: 'GHCR_USER',
                                                  passwordVariable: 'GHCR_TOKEN')]) {
                    sh '''
                        echo $GHCR_TOKEN | docker login ghcr.io -u $GHCR_USER --password-stdin
                        docker push $IMAGE:latest
                        docker push $IMAGE:$GIT_COMMIT
                    '''
                }
            }
        }
    }

    post {
        always {
            sh 'docker logout ghcr.io || true'
        }
    }
}