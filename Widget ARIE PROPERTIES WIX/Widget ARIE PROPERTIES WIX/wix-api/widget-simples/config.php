<?php
/**
 * Arquivo de configuração para o webhook Sienge->Wix
 */

return [
    // Configurações da API Wix
    'wix' => [
        'api_key' => 'YOUR_WIX_API_KEY',
        'site_id' => 'YOUR_WIX_SITE_ID',
        'collection_id' => 'Cliente',    // ID da coleção no Wix
        'api_base_url' => 'https://www.wixapis.com/wix-data/v1/collections'
    ],
    
    // Configurações do proxy atual
    'proxy' => [
        'url' => 'https://www.radioentrerios.com.br/wp-content/backends/cors-proxy.php?url=',
        'enabled' => true
    ],
    
    // Configurações da API Sienge
    'sienge' => [
        'base_url' => 'https://api.sienge.com.br/arieproperties/public/api/v1',
        'test_cpf' => '00000000001',
        'test_name' => 'Sample Client 1'
    ],
    
    // Configurações de senha
    'password' => [
        'length' => 8,
        'characters' => 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
    ],
    
    // Configurações de email
    'email' => [
        'from_name' => 'Arie Properties',
        'from_email' => 'noreply@arieproperties.com',
        'subject' => 'Bem-vindo à Arie Properties - Seus dados de acesso',
        'portal_url' => 'https://seusite.wixsite.com/portal-cliente' // Substitua pela URL do seu portal
    ],
    
    // Configurações de log
    'logging' => [
        'enabled' => true,
        'file' => __DIR__ . '/webhook-logs.txt',
        'max_size' => 10485760 // 10MB
    ],
    
    // Configurações de segurança
    'security' => [
        'webhook_secret' => '', // Token secreto para validar webhooks (opcional)
        'allowed_ips' => []     // IPs permitidos para chamar o webhook (opcional)
    ]
];
?>